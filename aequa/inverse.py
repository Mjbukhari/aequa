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
