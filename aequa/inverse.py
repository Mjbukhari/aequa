"""
Inverse problems with guarantees: fit rheological parameters to velocity measurements, then certify.

Data model: measurements d_i of the window average of the velocity over disjoint squares omega_i in the
fluid (side s_i, area A_i = s_i^2), as in PIV; point data are treated as windows of equal area.
Misfit of any field w:   M(w) = ( sum_i A_i |avg_{omega_i} w - d_i|^2 )^{1/2}.

For the trained network v (exactly admissible) and the true solution u_kappa of the model with the
fitted parameters kappa, Jensen and the Friedrichs inequality on chords (H^1_0, divergence free) give
    | M(u_kappa) - M(v) | <= ||u_kappa - v||_L2 <= C_F ||eps(u_kappa - v)||,   C_F = sqrt2 L_min / pi,
and ||eps(u_kappa - v)|| <= B_v by the certificate (Stokes: B_v = sqrt(G/nu_*)). Hence the certified
misfit interval  [M(v) - C_F B_v,  M(v) + C_F B_v]  for the model with parameters kappa.
With a noise level delta (the misfit that measurement noise alone produces):
    M(v) - C_F B_v > delta  =>  the model with parameters kappa is PROVEN inconsistent with the data;
    M(v) + C_F B_v <= delta =>  it is proven consistent.
`inverse_scan` maps this over a parameter grid: every grid value proven inconsistent is excluded.

Identifiability: with velocity data and velocity boundary data, the velocity is unchanged when all
stresses are scaled together (K, tau_y, eta_inf -> c K, c tau_y, c eta_inf), so only ratios can be
fitted; fix one of them (default: K) unless force or pressure data are added.
"""
import math
import numpy as np
import torch

from .solver import Solver, DT
from .rheology import HerschelBulkleySolvent, Law


class _TrainHBS(Law):
    """Herschel-Bulkley-solvent law with differentiable parameters, for training only.
    F* by the envelope theorem: F*(t) = t g* - F(g*), g* = (F')^{-1}(t) found by bisection (detached);
    value and both gradients (in t and in the parameters) are exact up to the bisection."""
    def __init__(self, base, raw, fit):
        self.base, self.raw, self.fit = base, raw, fit
        self.p, self.floor, self.shear_thinning = base.p, base.floor, base.shear_thinning
        self.yield_stress, self._pr, self.name = base.yield_stress, base._pr, base.name + ' [training]'
    def params(self):
        b = self.base; dev = next(iter(self.raw.values())).device if self.raw else None
        K = torch.exp(self.raw['K']) if 'K' in self.fit else torch.tensor(b.K, dtype=DT, device=dev)
        n = torch.sigmoid(self.raw['n']) if 'n' in self.fit else torch.tensor(b.n, dtype=DT, device=dev)
        ty = torch.exp(self.raw['tau_y']) if 'tau_y' in self.fit else torch.tensor(b.ty, dtype=DT, device=dev)
        return K, n, ty, b.ei
    def values(self):
        K, n, ty, ei = self.params()
        return dict(K=float(K), n=float(n), tau_y=float(ty), eta_inf=ei)
    def F(self, g):
        K, n, ty, ei = self.params()
        return ty*g + K*g.clamp_min(0)**(n + 1)/(n + 1) + 0.5*ei*g*g
    def dF(self, g):
        K, n, ty, ei = self.params()
        return ty + K*g.clamp_min(0)**n + ei*g
    def Fstar(self, t):
        with torch.no_grad():
            t0 = t.detach().clamp_min(0)
            lo = torch.zeros_like(t0); hi = torch.ones_like(t0)
            for _ in range(200):
                need = self.dF(hi) < t0
                if not bool(need.any()): break
                hi = torch.where(need, 2*hi, hi)
            for _ in range(80):
                mid = 0.5*(lo + hi); up = self.dF(mid) > t0
                hi = torch.where(up, mid, hi); lo = torch.where(up, lo, mid)
            g = 0.5*(lo + hi)
            K, n, ty, ei = self.params()
            act = t0 > ty
        val = t*g - self.F(g)
        return torch.where(act, val, torch.zeros_like(val))


def _window_rule(points, side, ng=4):
    """Gauss points and weights (summing to 1) for the average over each square window"""
    gx, gw = np.polynomial.legendre.leggauss(ng)
    ox = 0.5*np.add.outer(gx, 0*gx).ravel(); oy = 0.5*np.add.outer(0*gx, gx).ravel()
    ww = np.outer(gw, gw).ravel()/4
    side = np.broadcast_to(np.asarray(side, float), (len(points),))
    Q = points[:, None, :] + side[:, None, None]*np.stack([ox, oy], -1)[None]
    return Q, ww


def misfit(S, points, values, side):
    """M(v) = (sum_i A_i |avg_i v - d_i|^2)^(1/2) with exact window averages (Gauss rule on each square)"""
    Q, ww = _window_rule(points, side)
    f = S.evaluate(Q.reshape(-1, 2), keys=('u', 'v'))
    u = (f['u'].reshape(len(points), -1)*ww).sum(1); v = (f['v'].reshape(len(points), -1)*ww).sum(1)
    A = np.broadcast_to(np.asarray(side, float), (len(points),))**2
    return math.sqrt((A*((u - values[:, 0])**2 + (v - values[:, 1])**2)).sum())


class InverseResult:
    def __init__(self, res, params, M, CF, B_v, B_label, delta, fit):
        self.res, self.params, self.M, self.CF, self.B_v, self.B_label, self.delta, self.fit = \
            res, params, M, CF, B_v, B_label, delta, fit

    @property
    def interval(self):
        if self.B_v is None: return None
        w = self.CF*self.B_v
        return (max(0.0, self.M - w), self.M + w)

    @property
    def verdict(self):
        I = self.interval
        if I is None or self.delta is None: return 'undecided'
        if I[0] > self.delta: return 'proven inconsistent with the data'
        if I[1] <= self.delta: return 'proven consistent with the data'
        return 'undecided (certificate too wide)'

    def summary(self):
        L = ["AEQUA inverse problem",
             "  fitted parameters: " + ", ".join(f"{k} = {v:.5g}" + (" (fitted)" if k in self.fit else "")
                                                for k, v in self.params.items()),
             f"  misfit of the network  M(v) = {self.M:.4e}   [quadrature: exact window averages]"]
        if self.B_v is not None:
            lo, hi = self.interval
            L.append(f"  certified: ||eps(u - v)|| <= {self.B_v:.4e}  [{self.B_label}],  C_F = {self.CF:.4g}")
            L.append(f"  certified misfit of the model itself:  M(u) in [{lo:.4e}, {hi:.4e}]")
        else:
            L.append(f"  no certified misfit interval: {self.B_label}")
        if self.delta is not None:
            L.append(f"  noise level delta = {self.delta:.4e}:  {self.verdict}")
        return "\n".join(L)


def _cert_bound(res, law, rho):
    nu = law.floor
    if rho == 0:
        if nu > 0: return math.sqrt(res.G/nu), 'Stokes, floor nu_* (Thm 2.1)'
        return None, 'law without a viscosity floor (use HerschelBulkleySolvent)'
    if res.theta is not None and res.theta < 1 and nu > 0:
        return math.sqrt(res.G/(nu*(1 - res.theta))), f'theta = {res.theta:.3f} < 1'
    h = getattr(res, 'inertia', {}).get('hybrid', {})
    if h.get('ok'): return h['bound'], f"theta = {res.theta:.3f} < 2 (Thm 9.1)"
    k = getattr(res, 'inertia', {}).get('kantorovich', {})
    if k.get('ok'): return k['rho_minus'], 'Kantorovich (Thm 9.4), sigma estimated'
    return None, 'no inertial certificate applies'


def inverse(domain, bcs, points, values, law0, fit=('tau_y', 'n'), side=None, delta=None, rho=0.0,
            iters=3000, polish_iters=1500, lbfgs=100, w_data=10.0, width=48, depth=4, batch=1536,
            lr=3e-3, seed=0, verbose=True, warm_start=None, device='auto'):
    """fit the parameters `fit` of a HerschelBulkleySolvent law to window-averaged velocity data,
    then certify the fitted model. points (N, 2) window centres, values (N, 2) measured velocities,
    side: window side (scalar or (N,)); default: equal-area windows covering the data region."""
    from .api import Result
    from .theta import theta_bound
    if not isinstance(law0, HerschelBulkleySolvent):
        raise TypeError("inverse(): law0 must be a HerschelBulkleySolvent (Newtonian, Bingham and HB are special "
                        "cases with small eta_inf)")
    points = np.asarray(points, float); values = np.asarray(values, float)
    if side is None: side = math.sqrt(domain.area()/len(points))*0.5
    Q, ww = _window_rule(points, side)
    if not domain.inside(Q[..., 0].ravel(), Q[..., 1].ravel()).all():
        raise ValueError("some measurement windows leave the fluid domain")
    domain.set_bc(bcs)
    S = Solver(domain, law0, rho=rho, width=width, depth=depth, seed=seed, device=device, precision='double')
    dev = S.device
    if warm_start is not None:
        S.load_state_dict(warm_start.res.solver.state_dict() if isinstance(warm_start, InverseResult) else warm_start)
    raw = {}
    if 'K' in fit: raw['K'] = torch.tensor(math.log(law0.K), dtype=DT, device=dev, requires_grad=True)
    if 'n' in fit: raw['n'] = torch.tensor(math.log(law0.n/(1 - law0.n + 1e-9)), dtype=DT, device=dev, requires_grad=True)
    if 'tau_y' in fit: raw['tau_y'] = torch.tensor(math.log(max(law0.ty, 1e-6)), dtype=DT, device=dev, requires_grad=True)
    tl = _TrainHBS(law0, raw, fit)
    Qt = torch.tensor(Q.reshape(-1, 2), dtype=DT, device=dev); wwt = torch.tensor(ww, dtype=DT, device=dev)
    Dt = torch.tensor(values, dtype=DT, device=dev)
    A = float(domain.area())
    scale = S.Ss*S.Us/S.Ls*A/S.Us**2          # gap units / (velocity^2)

    def data_loss(_S, X, w, f):
        Xq = Qt.clone().requires_grad_(True)
        g = _S.fields(Xq, smooth=0.0, need_dual=False)
        u = (g['u'].reshape(len(points), -1)*wwt).sum(1); v = (g['v'].reshape(len(points), -1)*wwt).sum(1)
        return w_data*scale*((u - Dt[:, 0])**2 + (v - Dt[:, 1])**2).mean()

    # 1. joint training of the networks and the parameters on gap + data misfit
    S.law = tl
    S.extra_losses = [data_loss]
    S.train(iters=iters, n=batch, lr=lr, verbose=max(1, iters//5) if verbose else 0, lbfgs=lbfgs,
            params=S.param_group('all') + list(raw.values()))
    vals = tl.values()
    if verbose: print("  fitted:", {k: round(v, 6) for k, v in vals.items()}, flush=True)
    # 2. fix the parameters, polish on the gap alone (the certified pair)
    law = HerschelBulkleySolvent(vals['K'], vals['n'], vals['tau_y'], law0.ei)
    S.law = law
    S.extra_losses = []
    S.train(iters=polish_iters, n=batch, lr=lr*0.3, verbose=0, lbfgs=lbfgs)
    gap = S.certify_gap()
    th = theta_bound(S, s=0.1*S.Us/S.Ls, target=0.1, verbose=False) if rho > 0 else None
    res = Result(S, gap, th, 0.0, 0.1)
    if rho > 0:
        from .inertia import certify_inertia
        certify_inertia(res, verbose=False)
    x0, x1, y0, y1 = domain.bbox
    CF = math.sqrt(2)*min(x1 - x0, y1 - y0)/math.pi
    B_v, lab = _cert_bound(res, law, rho)
    out = InverseResult(res, vals, misfit(S, points, values, side), CF, B_v, lab, delta, fit)
    if verbose: print(out.summary())
    return out


def inverse_scan(domain, bcs, points, values, law_of, grid, side=None, delta=None, rho=0.0,
                 iters=2000, lbfgs=100, width=48, depth=4, seed=0, verbose=True):
    """forward solves on a parameter grid (warm-started along the grid): for each grid value kappa,
    law_of(kappa) -> law, the certified misfit interval of the model at kappa and its verdict.
    Grid values whose certified lower misfit exceeds delta are proven inconsistent with the data."""
    from .api import solve
    points = np.asarray(points, float); values = np.asarray(values, float)
    if side is None: side = math.sqrt(domain.area()/len(points))*0.5
    x0, x1, y0, y1 = domain.bbox
    CF = math.sqrt(2)*min(x1 - x0, y1 - y0)/math.pi
    rows, prev = [], None
    for kappa in grid:
        law = law_of(kappa)
        res = solve(domain, law, bcs, rho=rho, iters=iters, lbfgs=lbfgs, width=width, depth=depth, seed=seed,
                    verbose=False, warm_start=prev)
        B_v, lab = _cert_bound(res, law, rho)
        M = misfit(res.solver, points, values, side)
        lo = max(0.0, M - CF*B_v) if B_v is not None else None
        hi = M + CF*B_v if B_v is not None else None
        verdict = ('undecided' if (delta is None or lo is None) else
                   'inconsistent' if lo > delta else 'consistent' if hi <= delta else 'undecided')
        rows.append(dict(kappa=kappa, G=res.G, M=M, lo=lo, hi=hi, verdict=verdict))
        if verbose:
            print(f"  kappa = {kappa}: M(v) = {M:.4e}, certified M(u) in "
                  f"[{lo if lo is None else f'{lo:.4e}'}, {hi if hi is None else f'{hi:.4e}'}]  {verdict}", flush=True)
        prev = res
    return rows


# ============================================================================ data alarm (adjoint bound)
#
# Misfit M(w) = (sum_i A_i |avg_i w - d_i|^2)^(1/2). With s_i = (avg_i v - d_i)/M(v) (unit in the A-weighted norm)
# put L(w) = sum_i A_i (avg_i w - d_i).s_i. Cauchy-Schwarz: M(w) >= L(w) for every w, and L(v) = M(v).
# L(u) - L(v) = l(u - v), l(w) = int g.w, g = sum_i s_i 1_{omega_i}.
# Adjoint (Newtonian, viscosity mu): z in H^1_0, div z = 0, 2 mu (eps z, eps w) = l(w) for all such w.
# Then l(u - v) = (m - 2 mu eps v, eps z) exactly (m equilibrated, v admissible), and for any adjoint pair
# (z_h, n_h) with gap G_z:
#     | l(u - v) - c | <= ||m - 2 mu eps v|| ||eps(z - z_h)|| <= 2 sqrt(G_v G_z),   c = (m - 2 mu eps v, eps z_h).
# Hence the certified LOWER bound   M(u) >= M(v) + c - 2 sqrt(G_v G_z)   (second order in the gaps).
# Adjoint stress: n = m_net + sigma_f, sigma_f smooth with div sigma_f = -g:
#     sigma_f = -(grad Phi + grad Phi^T) + (div Phi) I,  Lap Phi_k = g_k,  Phi_k = (1/2pi) log * g_k
# (traceless in 2D, continuous; gradients of the logarithmic potential of a rectangle in closed form).

def _G(X, t):
    aX = X.abs()
    return t*torch.log(X*X + t*t + 1e-300) - 2*t + 2*aX*torch.atan(t/aX.clamp_min(1e-300))


def _rect_potential_grad(x, y, a, b, c, d):
    """gradient of Phi = (1/2pi) int_R log|x - xi| dxi over R = [a, b] x [c, d] (closed form)"""
    k = 1.0/(4*math.pi)
    px = k*(_G(x - a, d - y) - _G(x - a, c - y) - _G(x - b, d - y) + _G(x - b, c - y))
    py = k*(_G(y - c, b - x) - _G(y - c, a - x) - _G(y - d, b - x) + _G(y - d, a - x))
    return px, py


class _WindowStress:
    """sigma_f for g = sum_i s_i 1_{omega_i}; returned as the solver's extra_stress (= -dev sigma_f)"""
    def __init__(self, points, side, s):
        self.P = np.asarray(points, float); self.h = 0.5*np.broadcast_to(np.asarray(side, float), (len(points),))
        self.s = np.asarray(s, float)
    def sigma(self, X):
        x, y = X[:, 0], X[:, 1]
        d11 = d12 = d21 = d22 = 0.0                     # d_kj = d_j Phi_k
        for (cx, cy), h, (s1, s2) in zip(self.P, self.h, self.s):
            px, py = _rect_potential_grad(x, y, cx - h, cx + h, cy - h, cy + h)
            d11 = d11 + s1*px; d12 = d12 + s1*py; d21 = d21 + s2*px; d22 = d22 + s2*py
        s11 = -2*d11 + (d11 + d22)                       # = d22 - d11 (traceless)
        s12 = -(d12 + d21)
        return s11, s12
    def __call__(self, X):
        with torch.no_grad():
            s11, s12 = self.sigma(X.detach())
        return -s11, -s12


class AlarmResult:
    def __init__(self, **kw): self.__dict__.update(kw)
    @property
    def verdict(self):
        if self.delta is None: return 'no noise level given'
        if self.M_lower > self.delta: return 'ALARM: data and model are proven inconsistent'
        return 'no alarm (consistent within the certified bounds)'
    def summary(self):
        L = ["AEQUA data alarm (adjoint bound, Newtonian)",
             f"  misfit of the model network          M(v) = {self.M_v:.4e}   ({self.n} windows)",
             f"  forward gap G_v = {self.G_v:.3e},  adjoint gap G_z = {self.G_z:.3e},  correction c = {self.c:+.4e}",
             f"  certified: misfit of the true model solution  M(u) >= {self.M_lower:.4e}   "
             f"(= M(v) + c - 2 sqrt(G_v G_z), second order)"]
        if self.M_upper is not None:
            L.append(f"  certified: M(u) <= {self.M_upper:.4e}   (first order, Friedrichs)")
        if self.delta is not None:
            L.append(f"  noise level delta = {self.delta:.4e}:  {self.verdict}")
        return "\n".join(L)


def data_alarm(domain, law, bcs, points, values, side, delta=None, forward=None, iters=4000, adj_iters=4000,
               lbfgs=200, width=48, depth=4, seed=0, verbose=True, device='auto'):
    """certified test of velocity data (window averages, e.g. PIV or a CFD export) against a Newtonian Stokes
    model with boundary data bcs. forward: an aq.solve result for the model (solved here if None)."""
    from .api import solve
    from .rheology import Newtonian
    from .geometry import NoSlip
    if not isinstance(law, Newtonian):
        raise TypeError("data_alarm: Newtonian law only (the second-order adjoint bound needs a linear law)")
    mu = law.mu
    points = np.asarray(points, float); values = np.asarray(values, float)
    if forward is None:
        forward = solve(domain, law, bcs, iters=iters, lbfgs=lbfgs, width=width, depth=depth, seed=seed,
                        verbose=False, device=device)
    S = forward.solver
    Q, ww = _window_rule(points, side)
    f = S.evaluate(Q.reshape(-1, 2), keys=('u', 'v'))
    av = np.c_[(f['u'].reshape(len(points), -1)*ww).sum(1), (f['v'].reshape(len(points), -1)*ww).sum(1)]
    A = np.broadcast_to(np.asarray(side, float), (len(points),))**2
    diff = av - values
    M_v = math.sqrt((A*(diff**2).sum(1)).sum())
    s = diff/M_v
    # adjoint problem: homogeneous Dirichlet data, window source through the extra stress
    tags = sorted({pc.tag for pc in domain.pieces_all})
    adj_bcs = {t: NoSlip() for t in tags}
    domain.set_bc(adj_bcs)
    Sz = Solver(domain, law, width=width, depth=depth, seed=seed + 1, device=device, precision='double')
    Sz.extra_stress = _WindowStress(points, side, s)
    # homogeneous data leave the solver's velocity scale at ~0: set the scales from the source instead
    g_amp = float(np.abs(s).max())
    area_w = float(np.broadcast_to(np.asarray(side, float), (len(points),)).__pow__(2).sum())
    Sz.Us = g_amp*area_w/(4*math.pi*mu)                  # z ~ (source mass)/(4 pi mu) (Stokeslet scale)
    Sz.Ss = 2*mu*Sz.Us/Sz.Ls + 1e-300
    Sz.train(iters=adj_iters, n=1536, lr=3e-3, verbose=0, lbfgs=lbfgs)
    gz = Sz.certify_gap()
    # correction c = (m - 2 mu eps v, eps z_h) on two rules. The two solvers share the domain, whose boundary
    # data feed the lifts: evaluate the adjoint under the adjoint data, the forward pair under the model data.
    x0, x1, y0, y1 = domain.bbox
    rules = [S.rule(h, ng) for h, ng in ((min(x1 - x0, y1 - y0)/40, 24), (min(x1 - x0, y1 - y0)/20, 12))]
    fzs = [Sz.evaluate(R.P, keys=('e11', 'e12')) for R in rules]
    domain.set_bc(bcs)
    vals = []
    for R, fz in zip(rules, fzs):
        fv = S.evaluate(R.P, keys=('m11', 'm12', 'e11', 'e12'))
        r11, r12 = fv['m11'] - 2*mu*fv['e11'], fv['m12'] - 2*mu*fv['e12']
        vals.append(float((R.W*2*(r11*fz['e11'] + r12*fz['e12'])).sum()))
    c, c_err = vals[0], abs(vals[0] - vals[1])
    G_v, G_z = forward.G, gz['G_up']
    M_lower = M_v + c - c_err - 2*math.sqrt(G_v*G_z)
    CF = math.sqrt(2)*min(x1 - x0, y1 - y0)/math.pi
    M_upper = M_v + CF*math.sqrt(G_v/law.floor)
    out = AlarmResult(M_v=M_v, c=c, c_err=c_err, G_v=G_v, G_z=G_z, M_lower=max(M_lower, 0.0), M_upper=M_upper,
                      delta=delta, n=len(points), forward=forward, adjoint=Sz)
    if verbose: print(out.summary())
    return out
