"""
Coupled models with certificates: heat (viscous heating, temperature-dependent viscosity), thixotropy
(structure parameter lambda), FENE-P viscoelasticity (conformation tensor A).

Pattern. The flow is the usual Aequa pair (v, m): v exactly admissible, m exactly equilibrated. The
auxiliary field c_h (T, lambda or A) is a second network with its boundary data built in. While the flow is
trained, c_h is frozen and enters the flow as a pointwise viscosity factor a(c_h) or as a known extra stress
tau(c_h); while c_h is trained, the flow is frozen. After a few rounds both are certified together:

    flow:   2 a_min nu_* ||eps(u - v)|| <= ||r_h|| + (coupling) ||c - c_h||        (monotonicity, Frobenius norms)
    aux:    ||c - c_h|| <= (aux residual bound) + (coupling) ||eps(u - v)||

with r_h = m_s - a(c_h) S(eps v) the computable constitutive residual (m_s = m - tau(c_h)). Solving the
two inequalities gives the bounds; when the loop gain is >= 1 no bound is claimed.

Constants (2D, H^1_0, bounding box Lx x Ly, diameter D):
    Friedrichs     ||w|| <= C_F ||grad w||,             C_F = 1/(pi sqrt(1/Lx^2 + 1/Ly^2))
    div-free       ||grad w|| = sqrt2 ||eps(w)||          (w in H^1_0, div w = 0)
    Ladyzhenskaya  ||w||_L4 <= sqrt2 ||w||^(1/2) ||grad w||^(1/2) <= c4 ||grad w||,  c4 = sqrt2 C_F^(1/2)   (vectors)
    Green, L1->L2  ||z||_L2 <= C_G ||g||_L1  for -k Lap z = g, z = 0 on the boundary,  C_G = D/(k sqrt(8 pi))
                   (comparison of the Dirichlet Green function with the disc of radius D around the source)

Labels as in the rest of the library: [quadrature] integrals on two deterministic rules (fine value plus
|fine - coarse|), [sampled] suprema over the fine rule's points (not rigorous maxima), [tube] statements that
hold under a stated pointwise assumption.
"""
import math
import time
import numpy as np
import torch
from torch import nn

from .solver import Solver, DT, d1

# ----------------------------------------------------------------------------- helpers

class AuxNet(nn.Module):
    """MLP (x, y) -> k outputs on normalised coordinates"""
    def __init__(self, k, width=32, depth=3, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed + 101)
        layers, nin = [], 2
        for _ in range(depth):
            lin = nn.Linear(nin, width).double()
            with torch.no_grad():
                lin.weight.copy_(torch.randn(lin.weight.shape, generator=g, dtype=DT)*math.sqrt(1.0/nin))
                lin.bias.zero_()
            layers += [lin, nn.Tanh()]; nin = width
        last = nn.Linear(nin, k).double()
        with torch.no_grad(): last.weight.mul_(0.1); last.bias.zero_()
        self.net = nn.Sequential(*layers, last)
    def forward(self, z): return self.net(z)


def constants(dom):
    x0, x1, y0, y1 = dom.bbox
    Lx, Ly = x1 - x0, y1 - y0
    CF = 1.0/(math.pi*math.sqrt(1.0/Lx**2 + 1.0/Ly**2))
    return dict(CF=CF, c4=math.sqrt(2.0)*math.sqrt(CF), D=math.hypot(Lx, Ly))


def tag_mask(dom, x, y, tags, m=2.0):
    """R-function distance to the boundary pieces carrying one of `tags` (zero exactly there)"""
    s = 0.0
    for pc in dom.pieces_all:
        if pc.tag in tags:
            s = s + pc.dist(x, y).clamp_min(1e-12)**(-m)
    if isinstance(s, float): raise ValueError(f"no boundary piece tagged {tags}")
    return s**(-1.0/m)


def strain_parts(f):
    """Frobenius quantities of the flow at points: |eps v|, |grad v|, S(eps v) direction helpers"""
    a, b = f['e11'], f['e12']
    eps_F = torch.sqrt(2*(a*a + b*b))
    grad_F = torch.sqrt(f['ux']**2 + f['uy']**2 + f['vx']**2 + f['vy']**2)
    return eps_F, grad_F


def law_stress(law, f):
    """S(eps v) components (dev, 11 and 12) and the dissipation S:eps = F'(gd) gd  (S = 2 F'(gd)/gd eps)"""
    gd = f['gdot'].clamp_min(1e-12)
    dF = law.dF(gd)
    ratio = 2*dF/gd
    return ratio*f['e11'], ratio*f['e12'], dF*f['gdot']


def near_vertices(dom, P, rho):
    """boolean mask of points within rho of a boundary vertex"""
    if not dom.vertices: return np.zeros(len(P), bool)
    V = np.array([v['V'] for v in dom.vertices])
    d = np.min(np.linalg.norm(P[:, None, :] - V[None], axis=2), 1)
    return d < rho


def default_rho(dom):
    x0, x1, y0, y1 = dom.bbox
    return 1e-3*min(x1 - x0, y1 - y0)


class TwoRules:
    """fine and coarse deterministic rules of a solver; integrals reported as fine + |fine - coarse|"""
    def __init__(self, S, h=None):
        x0, x1, y0, y1 = S.dom.bbox
        if h is None: h = min(x1 - x0, y1 - y0)/40
        self.fine, self.coarse = S.rule(h, 24), S.rule(2*h, 12)
    def l2(self, fn):
        vals = []
        for R in (self.fine, self.coarse):
            vals.append(float((R.W*fn(R.P)).sum()))
        return math.sqrt(max(vals[0], 0.0) + abs(vals[0] - vals[1]))
    def integral(self, fn):
        vals = [float((R.W*fn(R.P)).sum()) for R in (self.fine, self.coarse)]
        return vals[0] + abs(vals[0] - vals[1])
    def sup(self, fn):
        return float(np.max(fn(self.fine.P)))


def check_lift(fn, n_out, name):
    """the certificate differentiates the lift: refuse a lift that torch cannot differentiate"""
    X = torch.tensor([[0.123, 0.0457], [0.31, -0.2]], dtype=DT, requires_grad=True)
    out = fn(X[:, 0], X[:, 1])
    outs = out if isinstance(out, (tuple, list)) else (out,)
    for o in outs:
        o = torch.as_tensor(o)
        if not o.requires_grad or torch.autograd.grad(o.sum(), X, allow_unused=True, retain_graph=True)[0] is None:
            raise ValueError(f"{name} must be built from torch operations on (x, y) (it is differentiated); "
                             f"a numpy function or a detached tensor gives wrong certificates. "
                             f"Use aequa.coupled.torch_profile(fn_numpy, y0, y1) for a 1D profile.")


def torch_profile(fn, a, b, deg=48):
    """differentiable torch version of a smooth 1D function on [a, b] (Chebyshev interpolant; the
    interpolation error, max over 4000 points, is stored in .err)"""
    from numpy.polynomial import chebyshev as C
    t = np.cos(np.pi*(np.arange(deg + 1) + 0.5)/(deg + 1))
    xs = 0.5*(a + b) + 0.5*(b - a)*t
    c = C.chebfit(t, fn(xs), deg)
    ct = torch.tensor(c, dtype=DT)
    def g(s):
        z = (2*s - (a + b))/(b - a)
        b1 = torch.zeros_like(z); b2 = torch.zeros_like(z)
        for k in range(deg, 0, -1):
            b1, b2 = 2*z*b1 - b2 + ct[k], b1
        return z*b1 - b2 + ct[0]
    xx = np.linspace(a, b, 4000)
    g.err = float(np.max(np.abs(g(torch.tensor(xx)).numpy() - fn(xx))))
    return g


def _chunks(P, fn, chunk=4096):
    return np.concatenate([fn(P[i:i + chunk]) for i in range(0, len(P), chunk)])


class CoupledResult:
    def __init__(self, name, solver, aux, info, lines):
        self.name, self.solver, self.aux, self.info, self.lines = name, solver, aux, info, lines
    def summary(self):
        return "\n".join(self.lines)
    def __repr__(self): return self.summary()


# ----------------------------------------------------------------------------- shared loop

class _Coupled:
    """alternating training of the flow (frozen aux) and the aux field (frozen flow)"""
    n_aux = 1

    def __init__(self, dom, law, bcs, width=48, depth=4, aux_width=32, aux_depth=3, seed=0, device='cpu'):
        dom.set_bc(bcs)
        self.dom, self.law = dom, law
        self.S = Solver(dom, law, width=width, depth=depth, seed=seed, device=device, precision='double')
        self.aux = AuxNet(self.n_aux_outputs(), aux_width, aux_depth, seed)
        x0, x1, y0, y1 = dom.bbox
        self.cx, self.cy, self.Ls = 0.5*(x0 + x1), 0.5*(y0 + y1), 0.5*max(x1 - x0, y1 - y0)
        self.K = constants(dom)

    def n_aux_outputs(self): return self.n_aux

    def z(self, X):
        return torch.stack([(X[:, 0] - self.cx)/self.Ls, (X[:, 1] - self.cy)/self.Ls], -1)

    def flow_fields(self, X):
        """flow fields at X with the flow frozen (derivatives w.r.t. X kept for aux residuals)"""
        return self.S.fields(X, smooth=0.0, need_dual=False)

    def train(self, rounds=3, flow_iters=1500, aux_iters=1500, lbfgs=100, batch=1536, lr=3e-3, verbose=True):
        t0 = time.time()
        for r in range(rounds):
            self.attach()
            self.S.train(iters=flow_iters, n=batch, lr=lr if r == 0 else lr/3, verbose=0, lbfgs=lbfgs)
            self.train_aux(aux_iters, batch, lr if r == 0 else lr/3, lbfgs)
            if verbose:
                print(f"  round {r + 1}/{rounds}: flow and {self.name} trained   [{time.time() - t0:.0f}s]", flush=True)
        self.attach()
        return self

    def train_aux(self, iters, batch, lr, lbfgs):
        opt = torch.optim.Adam(self.aux.parameters(), lr=lr)
        for p in self.S.parameters(): p.requires_grad_(False)
        try:
            for it in range(iters):
                X, w = self.S.sample(batch); X = X.detach().requires_grad_(True)
                loss = self.aux_loss(X, w)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if lbfgs:
                X, w = self.S.sample(4*batch); X = X.detach().requires_grad_(True)
                opt2 = torch.optim.LBFGS(self.aux.parameters(), lr=0.5, max_iter=lbfgs, history_size=50,
                                         line_search_fn='strong_wolfe')
                def closure():
                    opt2.zero_grad(); l = self.aux_loss(X, w); l.backward(); return l
                opt2.step(closure)
        finally:
            for p in self.S.parameters(): p.requires_grad_(True)

    def pointwise(self, P, keys):
        """evaluate named pointwise quantities (numpy) at points P, in chunks"""
        out = {k: [] for k in keys}
        for i in range(0, len(P), 2048):
            X = torch.tensor(P[i:i + 2048], dtype=DT, requires_grad=True)
            q = self.quantities(X)
            for k in keys: out[k].append(q[k].detach().numpy())
        return {k: np.concatenate(v) for k, v in out.items()}


def _flow_residual(law, f, af):
    """|m_s - a S(eps v)|_F^2 pointwise"""
    s11, s12, _ = law_stress(law, f)
    r11, r12 = f['ms11'] - af*s11, f['ms12'] - af*s12
    return 2*(r11*r11 + r12*r12)


def _solve_loop_quadratic(c0, c1, c2):
    """A <= c0 + c1 A + c2 A^2: returns (A_minus, A_plus) with A in [0, A_minus] or A >= A_plus,
    or None if the inequality excludes nothing"""
    if c2 <= 0:
        return (c0/(1 - c1), math.inf) if c1 < 1 else None
    disc = (1 - c1)**2 - 4*c0*c2
    if c1 >= 1 or disc <= 0: return None
    s = math.sqrt(disc)
    return ((1 - c1) - s)/(2*c2), ((1 - c1) + s)/(2*c2)


# ----------------------------------------------------------------------------- heat

class ConstantViscosity:
    """a(T) = 1 (no temperature dependence; one-way coupling)"""
    def __call__(self, T): return torch.ones_like(T)
    def bounds(self, T_min): return dict(a_min=1.0, a_max=1.0, L_a=0.0)
    def __repr__(self): return 'ConstantViscosity()'


class Arrhenius:
    """a(T) = a_inf + (1 - a_inf) exp(-beta (T - T0)): viscosity falls with temperature towards a_inf > 0.
    On T >= T_min: a <= a(T_min), a >= a_inf, |a'| <= beta (1 - a_inf) exp(-beta (T_min - T0))."""
    def __init__(self, beta, T0, a_inf):
        if not (0 < a_inf < 1): raise ValueError("Arrhenius: need 0 < a_inf < 1")
        self.beta, self.T0, self.ai = beta, T0, a_inf
    def __call__(self, T): return self.ai + (1 - self.ai)*torch.exp(-self.beta*(T - self.T0))
    def value(self, T): return self.ai + (1 - self.ai)*math.exp(-self.beta*(T - self.T0))
    def bounds(self, T_min):
        e = math.exp(-self.beta*(T_min - self.T0))
        return dict(a_min=self.ai, a_max=self.ai + (1 - self.ai)*e, L_a=self.beta*(1 - self.ai)*e)
    def __repr__(self): return f'Arrhenius(beta={self.beta}, T0={self.T0}, a_inf={self.ai})'


class Heat(_Coupled):
    """steady Stokes flow of a(T) S(eps) with viscous heating:
        div(a(T) S(eps u)) = grad p,      -k Lap T = a(T) S(eps u):eps u,      T = T_D on the boundary.
    T_lift(x, y): any (torch) function equal to T_D on the boundary. lipschitz: L_S with
    |S(e1) - S(e2)| <= 2 L_S |e1 - e2| (Newtonian: mu)."""
    name = 'temperature'
    n_aux = 3                                   # T correction, flux sigma_x, sigma_y

    def __init__(self, dom, law, bcs, T_lift, k, viscosity=None, lipschitz=None, T_min=None, **kw):
        super().__init__(dom, law, bcs, **kw)
        check_lift(T_lift, 1, 'T_lift')
        self.T_lift, self.k = T_lift, float(k)
        self.visc = viscosity or ConstantViscosity()
        if lipschitz is None:
            if hasattr(law, 'mu'): lipschitz = law.mu
            else: raise ValueError("Heat: give lipschitz=L_S for this law (|S(e1)-S(e2)| <= 2 L_S |e1-e2|)")
        self.L_S = float(lipschitz)
        if law.floor <= 0: raise ValueError("Heat: the law needs a viscosity floor (nu_* > 0)")
        if T_min is None:                       # maximum principle: the source is >= 0, so T >= min T_D
            P = np.concatenate([pc.sample(400) for pc in dom.pieces_all])
            with torch.no_grad():
                T_min = float(T_lift(torch.tensor(P[:, 0]), torch.tensor(P[:, 1])).min())
        self.T_min = T_min
        P = np.concatenate([pc.sample(400) for pc in dom.pieces_all])
        with torch.no_grad():
            Tb = T_lift(torch.tensor(P[:, 0]), torch.tensor(P[:, 1]))
        self.Tscale = max(float(Tb.max() - Tb.min()), 1e-3*max(abs(float(Tb.mean())), 1.0))

    def T_and_flux(self, X):
        x, y = X[:, 0], X[:, 1]
        o = self.aux(self.z(X))
        T = self.T_lift(x, y) + self.dom.phi(x, y)*self.Tscale/self.Ls*o[:, 0]
        q = self.k*self.Tscale/self.Ls
        return T, q*o[:, 1], q*o[:, 2]

    def attach(self):
        def visc(X):
            with torch.no_grad():
                T, _, _ = self.T_and_flux(X.detach())
                return self.visc(T)
        self.S.visc_factor = visc

    def quantities(self, X, flow=None):
        f = flow if flow is not None else self.S.fields(X, smooth=0.0, need_dual=True)
        T, sx, sy = self.T_and_flux(X)
        gT = d1(T, X)
        div = d1(sx, X)[:, 0] + d1(sy, X)[:, 1]
        aT = self.visc(T)
        s11, s12, diss = law_stress(self.law, f)
        qh = aT*diss
        eps_F, _ = strain_parts(f)
        Sabs = torch.sqrt(2*(s11*s11 + s12*s12))
        g = 2*self.L_S*eps_F + Sabs
        return dict(T=T, flux_res=((sx - self.k*gT[:, 0])**2 + (sy - self.k*gT[:, 1])**2),
                    g4=g**4, S4=Sabs**4, d43=diss.abs()**(4.0/3.0),
                    eq_res=(div + qh)**2, rflow=_flow_residual(self.law, f, aT) if 'ms11' in f else None,
                    eps2=eps_F**2, S2=2*(s11*s11 + s12*s12), diss2=diss**2, Sabs=torch.sqrt(2*(s11*s11 + s12*s12)))

    def aux_loss(self, X, w):
        f = self.S.fields(X, smooth=0.0, need_dual=False)
        f = {k: (v.detach() if k in ('gdot', 'e11', 'e12') else v) for k, v in f.items()}
        q = self.quantities(X, flow=f)
        CF = self.K['CF']
        return (w*(q['flux_res']/self.k + 2*CF**2/self.k*q['eq_res'])).sum()

    def certify(self, h=None, verbose=True):
        """Certificate (all coupling through integral norms; no suprema):
        e_T = T - T_h = (T~ - T_h) + z1 + z2,  T~ the heat solution with the computed source q_h,
          ||grad(T~ - T_h)|| <= R_T                                    (Repin)
          z1: source a(T)[(S(eps u)-S(eps v)):eps v + S(eps v):eps w], linear in w:
              ||grad z1|| <= (c4s a_max/k) ||g||_L4 A,   g = 2 L_S|eps v| + |S(eps v)|   (H^-1 via Ladyzhenskaya)
          z2: source a(T)(S(eps u)-S(eps v)):eps w + (a(T)-a(T_h)) S(eps v):eps v, in L^1:
              ||z2||_Lp <= C_Gp ||.||_L1,  p = 2, 4                    (Green function in L^p)
        flow:  2 a_min nu_* A <= ||r_h|| + L_a ||S(eps v)||_L4 ||e_T||_L4."""
        S, K, law = self.S, self.K, self.law
        gap = S.certify_gap(h)
        rules = TwoRules(S, h)
        keys = ('flux_res', 'eq_res', 'rflow', 'eps2', 'g4', 'S4', 'd43', 'T')
        cache = {}
        def get(R):
            if id(R) not in cache: cache[id(R)] = self.pointwise(R.P, keys)
            return cache[id(R)]
        def integ(key):
            vals = [float((R.W*get(R)[key]).sum()) for R in (rules.fine, rules.coarse)]
            return max(vals[0], 0) + abs(vals[0] - vals[1])
        R_flow, R_flux, R_eq = math.sqrt(integ('rflow')), math.sqrt(integ('flux_res')), math.sqrt(integ('eq_res'))
        gL4, SL4, D43 = integ('g4')**0.25, integ('S4')**0.25, integ('d43')**0.75
        b = self.visc.bounds(self.T_min)
        CF, D, k = K['CF'], K['D'], self.k
        c4s = 2**0.25*math.sqrt(CF)
        CG2 = D/(k*math.sqrt(8*math.pi))
        CG4 = (1.0/(2*math.pi*k))*(2*math.pi*0.75)**0.25*math.sqrt(D)
        R_T = (R_flux + CF*R_eq)/k
        den = 2*b['a_min']*law.floor
        lines = [f"AEQUA coupled certificate: heat (viscous heating), law {law}, viscosity {self.visc}, k = {k}",
                 f"  [quadrature] flow residual ||m_s - a(T_h) S(eps v)|| = {R_flow:.4e};  gap G = {gap['G_up']:.4e}",
                 f"  [quadrature] heat: ||sigma - k grad T_h|| = {R_flux:.4e}, ||div sigma + q_h|| = {R_eq:.4e}  "
                 f"=> ||grad(T~ - T_h)|| <= {R_T:.4e}  (Repin)",
                 f"  [quadrature] ||g||_L4 = {gL4:.4e}, ||S(eps v)||_L4 = {SL4:.4e}, ||S:eps||_L4/3 = {D43:.4e}",
                 f"  constants: C_F = {CF:.4f}, c4 = {c4s:.4f}, C_G2 = {CG2:.4f}, C_G4 = {CG4:.4f};  T >= T_min = {self.T_min:.4g} "
                 f"(maximum principle), a in [{b['a_min']:.4g}, {b['a_max']:.4g}], |a'| <= {b['L_a']:.4g}, L_S = {self.L_S}"]
        info = dict(R_flow=R_flow, R_T=R_T, G=gap['G_up'])
        gl = 1 - CG4*b['L_a']*D43
        if gl <= 0:
            lines.append("  STATUS: temperature feedback too strong (C_G4 L_a ||S:eps||_L4/3 >= 1): no bound")
            info.update(A=None, E=None)
        else:
            g4 = 1.0/gl
            kz1 = c4s*b['a_max']*gL4/k                 # ||grad z1|| <= kz1 A
            kE = b['L_a']*SL4/den
            c0 = R_flow/den + kE*g4*c4s*R_T
            c1 = kE*g4*c4s*kz1
            c2 = kE*g4*CG4*b['a_max']*2*self.L_S
            sol = _solve_loop_quadratic(c0, c1, c2)
            if sol is None:
                lines.append("  STATUS: coupling loop gain >= 1 (strong viscous heating): no bound")
                info.update(A=None, E=None)
            else:
                A, Aplus = sol
                E4 = g4*(c4s*(R_T + kz1*A) + CG4*b['a_max']*2*self.L_S*A*A)
                E = CF*(R_T + kz1*A) + CG2*(b['a_max']*2*self.L_S*A*A + b['L_a']*D43*E4)
                info.update(A=A, A_plus=Aplus, E=E, E4=E4)
                if b['L_a'] == 0:
                    lines.append(f"  STATUS: one-way coupling. Every solution: ||eps(u - v)|| <= {A:.4e},  "
                                 f"||T - T_h||_L2 <= {E:.4e}")
                else:
                    lines.append(f"  STATUS: two-way coupling. Every solution (u, T) has either ||eps(u - v)|| <= {A:.4e} "
                                 f"and ||T - T_h||_L2 <= {E:.4e},  or ||eps(u - v)|| >= {Aplus:.4e}")
        res = CoupledResult('heat', S, self.aux, info, lines)
        if verbose: print(res.summary())
        return res


# ----------------------------------------------------------------------------- thixotropy

class Thixotropy(_Coupled):
    """Moore-type thixotropy, steady:
        div(2 (eta_inf + eta_s lambda) eps(u)) = grad p,
        u . grad lambda = k_a (1 - lambda) - k_b gd(u) lambda,   lambda = lambda_in on the inflow boundary.
    lambda_lift(x, y): (torch) function equal to lambda_in on the inflow pieces (tags `inflow`).
    The flow law passed to the solver is Newtonian(1); the viscosity is the factor eta_inf + eta_s lambda_h."""
    name = 'structure lambda'
    n_aux = 1

    def __init__(self, dom, bcs, eta_inf, eta_s, k_a, k_b, lambda_lift, inflow=('inlet',), **kw):
        from .rheology import Newtonian
        super().__init__(dom, Newtonian(1.0), bcs, **kw)
        self.ei, self.es, self.ka, self.kb = float(eta_inf), float(eta_s), float(k_a), float(k_b)
        check_lift(lambda_lift, 1, 'lambda_lift')
        self.lift, self.inflow = lambda_lift, tuple(inflow)
        self._check_outflow()

    def _check_outflow(self):
        """the transport estimate needs u.n >= 0 (n outward) on every non-inflow piece"""
        bad = []
        for pc in self.dom.pieces_all:
            if pc.tag in self.inflow: continue
            lo, hi, _ = pc.prange(); p = np.linspace(lo, hi, 201)
            B = pc.point(p); ub = np.asarray(self.dom.bcs[pc.tag](B), float)
            if ub.shape[0] == 2 and ub.shape[-1] != 2: ub = ub.T
            un_out = -(ub*pc.inward_normal(p)).sum(1)
            if un_out.min() < -1e-9: bad.append(pc.tag)
        if bad: raise ValueError(f"Thixotropy: inflow through pieces {bad}; list them in inflow=")

    def lam(self, X):
        x, y = X[:, 0], X[:, 1]
        return self.lift(x, y) + tag_mask(self.dom, x, y, self.inflow)/self.Ls*self.aux(self.z(X))[:, 0]

    def attach(self):
        def visc(X):
            with torch.no_grad():
                return self.ei + self.es*self.lam(X.detach())
        self.S.visc_factor = visc

    def quantities(self, X, flow=None):
        f = flow if flow is not None else self.S.fields(X, smooth=0.0, need_dual=True)
        l = self.lam(X); gl = d1(l, X)
        res = f['u']*gl[:, 0] + f['v']*gl[:, 1] - self.ka*(1 - l) + self.kb*f['gdot']*l
        eps_F, _ = strain_parts(f)
        out = dict(lam=l, res2=res**2, glam4=(gl[:, 0]**2 + gl[:, 1]**2)**2, eps2=eps_F**2, Sabs=2*eps_F, labs=l.abs())
        if 'ms11' in f: out['rflow'] = _flow_residual(self.law, f, self.ei + self.es*l)
        return out

    def aux_loss(self, X, w):
        f = self.S.fields(X, smooth=0.0, need_dual=False)
        f = {k: v.detach() for k, v in f.items()}
        return (w*self.quantities(X, flow=f)['res2']).sum()

    def certify(self, h=None, verbose=True):
        S, K = self.S, self.K
        gap = S.certify_gap(h)
        rules = TwoRules(S, h)
        cache = {}
        def get(R):
            if id(R) not in cache: cache[id(R)] = self.pointwise(R.P, ('res2', 'glam4', 'rflow', 'Sabs', 'labs'))
            return cache[id(R)]
        rho = default_rho(self.dom)
        nf = near_vertices(self.dom, rules.fine.P, rho)
        SB = math.sqrt(float((rules.fine.W[nf]*get(rules.fine)['Sabs'][nf]**2).sum()))
        def integ(key):
            vals = [float((R.W*get(R)[key]).sum()) for R in (rules.fine, rules.coarse)]
            return max(vals[0], 0) + abs(vals[0] - vals[1])
        R_flow, R_lam = math.sqrt(integ('rflow')), math.sqrt(integ('res2'))
        gL4 = integ('glam4')**0.25
        S_inf = float(get(rules.fine)['Sabs'][~nf].max()); l_inf = float(get(rules.fine)['labs'].max())
        Lam = 1.0 + l_inf                               # |lambda - lambda_h| <= Lam pointwise (0 <= lambda <= 1)
        CF, c4 = K['CF'], K['c4']
        den = 2*self.ei                                 # a_min nu_* with a >= eta_inf (0 <= lambda <= 1)
        # flow coupling: sup of S(eps v) away from the vertices, the pointwise bound Lam in discs B_rho around them
        a0, a1 = (R_flow + self.es*Lam*SB)/den, self.es*S_inf/den
        b0 = R_lam/self.ka
        b1 = (c4*math.sqrt(2)*gL4 + self.kb*math.sqrt(2)*l_inf)/self.ka
        lines = [f"AEQUA coupled certificate: thixotropy (eta_inf = {self.ei}, eta_s = {self.es}, k_a = {self.ka}, k_b = {self.kb})",
                 f"  [quadrature] flow residual ||m - a(lambda_h) 2 eps(v)|| = {R_flow:.4e};  gap G = {gap['G_up']:.4e}",
                 f"  [quadrature] structure residual ||v.grad lambda_h - k_a(1 - lambda_h) + k_b gd(v) lambda_h|| = {R_lam:.4e}",
                 f"  [quadrature] ||grad lambda_h||_L4 = {gL4:.4e};  [sampled] sup|lambda_h| = {l_inf:.4f}, sup|S(eps v)| = {S_inf:.4e} "
                 f"outside discs of radius {rho:.1e} around the vertices (inside: ||S(eps v)||_L2 = {SB:.2e} with |lambda - lambda_h| <= {Lam:.3f})",
                 f"  loop: ||eps(u-v)|| <= {a0:.3e} + {a1:.3e} ||lambda - lambda_h||,   ||lambda - lambda_h|| <= {b0:.3e} + {b1:.3e} ||eps(u-v)||"]
        info = dict(R_flow=R_flow, R_lam=R_lam, G=gap['G_up'])
        if a1*b1 >= 1:
            lines.append(f"  STATUS: loop gain {a1*b1:.3f} >= 1: no bound"); info.update(A=None, E=None)
        else:
            A = (a0 + a1*b0)/(1 - a1*b1); E = b0 + b1*A
            info.update(A=A, E=E, gain=a1*b1)
            lines.append(f"  STATUS: every solution: ||eps(u - v)|| <= {A:.4e},  ||lambda - lambda_h||_L2 <= {E:.4e}   "
                         f"(loop gain {a1*b1:.3f}; sup values sampled)")
        res = CoupledResult('thixotropy', S, self.aux, info, lines)
        if verbose: print(res.summary())
        return res


# ----------------------------------------------------------------------------- FENE-P

def fenep_f(trA, b):
    return b/(b - trA)


class FENEP(_Coupled):
    """steady Stokes flow with a FENE-P polymer (2D conformation tensor A, trace of the 2x2 tensor):
        div(2 eta_s eps(u) + tau_p) = grad p,   tau_p = (eta_p/Wi)(f(tr A) A - I),   f = b/(b - tr A),
        u . grad A - (grad u) A - A (grad u)^T = -(1/Wi)(f(tr A) A - I),   A = A_in on the inflow boundary.
    A_lift(x, y) -> (A11, A12, A22) torch functions equal to A_in on the inflow pieces.
    The certificate is a TUBE statement: it holds for every solution with |A - A_h| <= delta pointwise."""
    name = 'conformation A'
    n_aux = 3

    def __init__(self, dom, bcs, eta_s, eta_p, Wi, b, A_lift, inflow=('inlet',), delta=0.5, **kw):
        from .rheology import Newtonian
        super().__init__(dom, Newtonian(eta_s), bcs, **kw)
        self.es, self.ep, self.Wi, self.b = float(eta_s), float(eta_p), float(Wi), float(b)
        check_lift(A_lift, 3, 'A_lift')
        self.lift, self.inflow, self.delta = A_lift, tuple(inflow), float(delta)
        Thixotropy._check_outflow(self)

    def A(self, X):
        x, y = X[:, 0], X[:, 1]
        L11, L12, L22 = self.lift(x, y)
        msk = tag_mask(self.dom, x, y, self.inflow)/self.Ls
        o = self.aux(self.z(X))
        return L11 + msk*o[:, 0], L12 + msk*o[:, 1], L22 + msk*o[:, 2]

    def tau(self, A11, A12, A22):
        f = fenep_f(A11 + A22, self.b); c = self.ep/self.Wi
        return c*(f*A11 - 1), c*f*A12, c*(f*A22 - 1)

    def attach(self):
        def extra(X):
            with torch.no_grad():
                t11, t12, t22 = self.tau(*self.A(X.detach()))
                return 0.5*(t11 - t22), t12            # deviatoric part; the trace goes into the pressure
        self.S.extra_stress = extra

    def quantities(self, X, flow=None):
        f = flow if flow is not None else self.S.fields(X, smooth=0.0, need_dual=True)
        A11, A12, A22 = self.A(X)
        g11, g12, g22 = d1(A11, X), d1(A12, X), d1(A22, X)
        u, v, ux, uy, vx, vy = f['u'], f['v'], f['ux'], f['uy'], f['vx'], f['vy']
        adv11 = u*g11[:, 0] + v*g11[:, 1]; adv12 = u*g12[:, 0] + v*g12[:, 1]; adv22 = u*g22[:, 0] + v*g22[:, 1]
        # (grad u) A + A (grad u)^T, grad u = [[ux, uy], [vx, vy]]
        st11 = 2*(ux*A11 + uy*A12)
        st12 = ux*A12 + uy*A22 + A11*vx + A12*vy
        st22 = 2*(vx*A12 + vy*A22)
        fA = fenep_f(A11 + A22, self.b)
        r11 = adv11 - st11 + (fA*A11 - 1)/self.Wi
        r12 = adv12 - st12 + fA*A12/self.Wi
        r22 = adv22 - st22 + (fA*A22 - 1)/self.Wi
        _, grad_F = strain_parts(f)
        gA2 = (g11**2).sum(1) + 2*(g12**2).sum(1) + (g22**2).sum(1)
        out = dict(res2=r11**2 + 2*r12**2 + r22**2, gA4=gA2**2, Aabs=torch.sqrt(A11**2 + 2*A12**2 + A22**2),
                   Babs=torch.sqrt((A11 - 1)**2 + 2*A12**2 + (A22 - 1)**2),
                   trA=A11 + A22, gradv=grad_F, A11=A11, A12=A12, A22=A22)
        if 'ms11' in f: out['rflow'] = _flow_residual(self.law, f, 1.0)
        return out

    def aux_loss(self, X, w):
        f = self.S.fields(X, smooth=0.0, need_dual=False)
        f = {k: v.detach() for k, v in f.items()}
        return (w*self.quantities(X, flow=f)['res2']).sum()

    def certify(self, h=None, verbose=True):
        S, K = self.S, self.K
        gap = S.certify_gap(h)
        rules = TwoRules(S, h)
        cache = {}
        def get(R):
            if id(R) not in cache: cache[id(R)] = self.pointwise(R.P, ('res2', 'gA4', 'rflow', 'Aabs', 'Babs', 'trA', 'gradv'))
            return cache[id(R)]
        def integ(key):
            vals = [float((R.W*get(R)[key]).sum()) for R in (rules.fine, rules.coarse)]
            return max(vals[0], 0) + abs(vals[0] - vals[1])
        R_flow, R_A = math.sqrt(integ('rflow')), math.sqrt(integ('res2'))
        gA4 = integ('gA4')**0.25
        fine = get(rules.fine)
        rho = default_rho(self.dom)
        nf = near_vertices(self.dom, rules.fine.P, rho)
        A_inf, tr_sup, B_inf = float(fine['Aabs'].max()), float(fine['trA'].max()), float(fine['Babs'].max())
        gv_inf = float(fine['gradv'][~nf].max())
        I_rho = float((rules.fine.W[nf]*fine['gradv'][nf]).sum())       # int over the discs of |grad v|
        d, b, Wi = self.delta, self.b, self.Wi
        CF, c4 = K['CF'], K['c4']
        lines = [f"AEQUA coupled certificate: FENE-P (eta_s = {self.es}, eta_p = {self.ep}, Wi = {Wi}, b = {b}), "
                 f"tube |A - A_h| <= delta = {d}",
                 f"  [quadrature] flow residual ||m_s - 2 eta_s eps(v)|| = {R_flow:.4e};  gap G = {gap['G_up']:.4e}",
                 f"  [quadrature] conformation residual = {R_A:.4e};  ||grad A_h||_L4 = {gA4:.4e}",
                 f"  [sampled]    sup|A_h| = {A_inf:.4f}, sup|A_h - I| = {B_inf:.4f}, sup tr A_h = {tr_sup:.4f}, sup|grad v| = {gv_inf:.4e} outside discs of radius "
                 f"{rho:.1e} around the vertices (inside: int |grad v| = {I_rho:.2e}, with |A - A_h| <= delta)"]
        info = dict(R_flow=R_flow, R_A=R_A, G=gap['G_up'])
        tr_max = tr_sup + math.sqrt(2)*d
        if tr_max >= b:
            lines.append("  STATUS: the tube reaches tr A = b (infinite extension): no bound"); info.update(A=None, E=None)
        else:
            f_max = b/(b - tr_max); L_f = f_max**2/b
            kappa = (1 - math.sqrt(2)*L_f*A_inf)/Wi - 2*gv_inf
            L_tau = f_max + L_f*math.sqrt(2)*A_inf
            a0, a1 = R_flow/(2*self.es), (self.ep/Wi)*L_tau/(2*self.es)
            if kappa <= 0:
                lines.append(f"  STATUS: relaxation does not beat stretching (1/Wi vs 2 sup|grad v| = {2*gv_inf:.3e}): no bound")
                info.update(A=None, E=None)
            else:
                b0 = R_A/kappa + d*math.sqrt(2*I_rho/kappa)        # disc part of the stretching term
                # coupling source grad w A_h + A_h grad w^T = 2 eps(w) + grad w B_h + B_h grad w^T,  B_h = A_h - I,
                # |grad w| = sqrt2 |eps w| in L2 (div-free, H^1_0); w.grad A_h via Ladyzhenskaya
                b1 = (2 + (2*d + c4*gA4 + 2*B_inf)*math.sqrt(2))/kappa
                lines.append(f"  loop: ||eps(u-v)|| <= {a0:.3e} + {a1:.3e} ||A - A_h||,   ||A - A_h|| <= {b0:.3e} + {b1:.3e} ||eps(u-v)||"
                             f"   (kappa = {kappa:.4f})")
                if a1*b1 >= 1:
                    lines.append(f"  STATUS: loop gain {a1*b1:.3f} >= 1: no bound"); info.update(A=None, E=None)
                else:
                    A = (a0 + a1*b0)/(1 - a1*b1); E = b0 + b1*A
                    info.update(A=A, E=E, gain=a1*b1, kappa=kappa)
                    lines.append(f"  STATUS [tube]: every solution with |A - A_h| <= {d} pointwise has "
                                 f"||eps(u - v)|| <= {A:.4e} and ||A - A_h||_L2 <= {E:.4e}   (loop gain {a1*b1:.3f})")
        res = CoupledResult('fene-p', S, self.aux, info, lines)
        if verbose: print(res.summary())
        return res


# ----------------------------------------------------------------------------- exact developed references

def fenep_viscometric_f(gd, Wi, b, iters=60):
    """f(gd) for steady shear of 2D FENE-P: the root f >= 1 of b f^3 - (b + 2) f^2 - 2 (Wi gd)^2 = 0
    (from 2/f + 2 Wi^2 gd^2/f^3 = b(1 - 1/f)). Newton from an upper bound: the cubic is convex and increasing
    there, so the iterates decrease monotonically to the root."""
    W2 = (Wi*torch.as_tensor(gd, dtype=DT))**2
    f = (b + 2)/b + (2*W2/b)**(1.0/3.0)
    for _ in range(iters):
        p = b*f**3 - (b + 2)*f**2 - 2*W2
        dp = 3*b*f**2 - 2*(b + 2)*f
        f = f - p/dp
    return f


class FENEPViscometric:
    """the shear-stress law of 2D FENE-P in steady shear: tau(gd) = eta_s gd + eta_p gd / f(gd) (for profiles)"""
    yield_stress = 0.0
    def __init__(self, eta_s, eta_p, Wi, b): self.es, self.ep, self.Wi, self.b = eta_s, eta_p, Wi, b
    def dF(self, g):
        g = torch.as_tensor(g, dtype=DT)
        return self.es*g + self.ep*g/fenep_viscometric_f(g, self.Wi, self.b)


class ThixoEquilibrium:
    """the shear-stress law of the Moore model at equilibrium: tau = (eta_inf + eta_s k_a/(k_a + k_b gd)) gd"""
    yield_stress = 0.0
    def __init__(self, eta_inf, eta_s, k_a, k_b): self.ei, self.es, self.ka, self.kb = eta_inf, eta_s, k_a, k_b
    def dF(self, g):
        g = torch.as_tensor(g, dtype=DT)
        return (self.ei + self.es*self.ka/(self.ka + self.kb*g))*g
