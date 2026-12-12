"""
Certify a velocity field computed elsewhere (FEM, CFD, PIV, another network): aq.check(...).

Given a field d (any callable (x, y) -> (u, v)), the checker
  1. fits the exactly admissible velocity v = curl(psi_D + phi^2 N + corner terms) to d
     (exact incompressibility and boundary data; loss int 2|eps(v) - eps(d)|^2 + |v - d|^2/L^2),
  2. freezes v and trains the stress half only, minimising the gap G(v, m) over equilibrated m,
  3. certifies:  for every solution u of the flow problem
        ||eps(u - v)|| <= B_v        (Stokes: B_v^2 = G/nu_*;  inertia: theta < 1 or the hybrid bound)
        ||eps(u - d)|| <= B_v + D,   D = ||eps(v - d)||   (triangle inequality; D on the rule)
     and, without a viscosity floor, the Bregman distance  E(v, u) <= G  (Stokes, Thm 2.1).
The gap density, computed from v and m alone, maps where the field is wrong.

Labels: B_v is a theorem applied to quadrature values of G; D is a quadrature value of the field
difference (exact for smooth d up to the rule's accuracy); with finite-difference strains of d
(no `grad` given) D carries the finite-difference error as well.
"""
import math
import numpy as np
import torch

from .solver import Solver, DT


def _as_np(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x, float)


class CheckResult:
    def __init__(self, res, D, info):
        self.res, self.D, self.info = res, D, info

    @property
    def G(self): return self.res.G

    def summary(self):
        i = self.info
        L = ["AEQUA check of an external velocity field",
             f"  fit of the admissible field v to the data:  D = ||eps(v - d)|| = {self.D:.4e}   "
             f"(relative {i['D_rel']:.3g}; ||v - d||_L2 = {i['L2_vd']:.3e})   [quadrature]"]
        if i['B_v'] is not None:
            L.append(f"  certified:  ||eps(u - v)|| <= {i['B_v']:.4e}   [{i['B_v_label']}]")
            L.append(f"  certified:  ||eps(u - d)|| <= B_v + D = {i['B_d']:.4e}   "
                     f"(relative to ||eps(v)||: {i['B_d_rel']:.3g})")
        else:
            L.append(f"  no norm bound: {i['B_v_label']}")
        if i.get('bregman') is not None:
            L.append(f"  certified (Stokes, any convex law): Bregman distance E(v, u) <= G = {self.G:.4e}   (Thm 2.1)")
        L.append("  details of the certificate for v:")
        L.append(self.res.summary())
        return "\n".join(L)

    def error_map(self, x, y):
        """local gap density at points: large where the field (or its stress) is wrong"""
        P = np.c_[np.ravel(x), np.ravel(y)]
        return self.res.solver.evaluate(P, keys=('gap',))['gap'].reshape(np.shape(x))


def check(domain, law, bcs, field, grad=None, rho=0.0, fit_iters=3000, dual_iters=3000, lbfgs=200,
          width=48, depth=4, batch=None, lr=3e-3, seed=0, theta=True, verbose=True, fd_step=None, device='auto'):
    """certify an external velocity field.
    field(x, y) -> (u, v) numpy arrays; grad(x, y) -> (ux, uy, vx, vy) optional (else central differences).
    domain/law/bcs/rho as in aq.solve; bcs are the data of the flow problem the field claims to solve."""
    from .api import Result
    from .theta import theta_bound
    domain.set_bc(bcs)
    S = Solver(domain, law, rho=rho, width=width, depth=depth, seed=seed, device=device)
    if batch is None: batch = 1536 if S.device.type == 'cpu' else 4096
    Lx = S.Ls
    h_fd = fd_step if fd_step is not None else 1e-5*Lx

    def data_at(X):
        P = _as_np(X)
        u, v = field(P[:, 0], P[:, 1])
        if grad is not None:
            ux, uy, vx, vy = grad(P[:, 0], P[:, 1])
        else:
            ex, ey = np.array([h_fd, 0.0]), np.array([0.0, h_fd])
            up, vp = field(*(P + ex).T); um, vm = field(*(P - ex).T)
            ux, vx = (np.asarray(up) - um)/(2*h_fd), (np.asarray(vp) - vm)/(2*h_fd)
            up, vp = field(*(P + ey).T); um, vm = field(*(P - ey).T)
            uy, vy = (np.asarray(up) - um)/(2*h_fd), (np.asarray(vp) - vm)/(2*h_fd)
        t = lambda a: torch.as_tensor(np.asarray(a, float), dtype=X.dtype, device=X.device)
        return t(u), t(v), t(ux), 0.5*(t(uy) + t(vx)), t(vy)

    U2, L2 = S.Us**2, Lx**2

    def fit_loss(_S, X, w, f):
        u, v, ux, e12, vy = data_at(X)
        # data strain: eps11 = ux, eps22 = vy (the data need not be divergence free); v has eps22 = -eps11
        de = 2*((f['e11'] - ux)**2 + (-f['e11'] - vy)**2)/2 + 2*(f['e12'] - e12)**2
        dv = ((f['u'] - u)**2 + (f['v'] - v)**2)/L2
        return (w*(de + dv)).sum()*L2/U2

    # 1. fit the admissible velocity to the data
    S.extra_losses = [fit_loss]
    S.train(iters=fit_iters, n=batch, lr=lr, verbose=max(1, fit_iters//5) if verbose else 0,
            lbfgs=lbfgs, params='primal', need_dual=False)
    # 2. stress only, on the gap
    S.extra_losses = []
    S.train(iters=dual_iters, n=batch, lr=lr, verbose=max(1, dual_iters//5) if verbose else 0,
            lbfgs=lbfgs, params='dual')
    # 3. certificate for v, and the distance to the data
    gap = S.certify_gap()
    th = theta_bound(S, s=0.1*S.Us/S.Ls, target=0.1, verbose=False) if (theta and rho > 0 and law.p > 1) else None
    res = Result(S, gap, th, 0.0, 0.1)
    if rho > 0 and law.p > 1:
        from .inertia import certify_inertia
        certify_inertia(res, verbose=False)
    Ds, L2s, Ev = [], [], []
    x0, x1, y0, y1 = domain.bbox; hq = min(x1 - x0, y1 - y0)/40
    for hh, ng in ((hq, 24), (2*hq, 12)):
        R = S.rule(hh, ng)
        X = torch.tensor(R.P, dtype=DT)
        u, v, ux, e12, vy = [_as_np(a) for a in data_at(X)]
        f = S.evaluate(R.P, keys=('u', 'v', 'e11', 'e12'))
        de = (f['e11'] - ux)**2 + (-f['e11'] - vy)**2 + 2*(f['e12'] - e12)**2
        Ds.append(float((de*R.W).sum()))
        L2s.append(float((((f['u'] - u)**2 + (f['v'] - v)**2)*R.W).sum()))
        Ev.append(float((2*(f['e11']**2 + f['e12']**2)*R.W).sum()))
    D = math.sqrt(Ds[0] + abs(Ds[0] - Ds[1]))
    nv = math.sqrt(Ev[0])
    nu = law.floor
    B_v, label = None, ''
    if rho == 0:
        if nu > 0:
            B_v, label = math.sqrt(res.G/nu), 'Stokes, floor nu_*: nu_* ||eps(u - v)||^2 <= E <= G (Thm 2.1, Prop. 4.1)'
        else:
            label = 'law without a viscosity floor: only the Bregman distance is bounded unconditionally'
    else:
        if res.theta is not None and res.theta < 1 and nu > 0:
            B_v, label = math.sqrt(res.G/(nu*(1 - res.theta))), f'theta = {res.theta:.3f} < 1 (Thm 6.1)'
        elif getattr(res, 'inertia', None) and res.inertia['hybrid']['ok']:
            B_v, label = res.inertia['hybrid']['bound'], f"theta = {res.theta:.3f} < 2 (Thm 9.1)"
        elif getattr(res, 'inertia', None) and res.inertia.get('kantorovich', {}).get('ok'):
            B_v = res.inertia['kantorovich']['rho_minus']
            label = 'Kantorovich ball (Thm 9.4), sigma from a Galerkin estimate'
        else:
            label = 'no inertial certificate applies (theta too large and Kantorovich condition not met)'
    info = dict(D_rel=D/max(nv, 1e-300), L2_vd=math.sqrt(L2s[0]), B_v=B_v, B_v_label=label,
                B_d=(B_v + D) if B_v is not None else None,
                B_d_rel=((B_v + D)/max(nv, 1e-300)) if B_v is not None else None,
                bregman=res.G if rho == 0 else None, norm_eps_v=nv)
    out = CheckResult(res, D, info)
    if verbose: print(out.summary())
    return out
