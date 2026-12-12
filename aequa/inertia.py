"""
Certificates for inertial flow beyond the gap regime theta < 1.

residual_norm      ||r||,  r = |m - S_a|, S_a the projection of m onto dPhi(eps(v))   [quadrature]
hybrid_bound       laws with a floor nu_* > 0 and theta < 2 (inertial notes, Thm 9.1 with Y = empty):
                       ||eps(u - v)|| <= ||r|| / (nu_* (2 - theta))
                   for every weak solution u; existence and, under (U), uniqueness near v.
oseen_infsup       sigma = inf-sup constant of the linearised operator at v,
                       <O beta, w> = int K eps(beta):eps(w) + rho [b(v, beta, w) + b(beta, v, w)],
                   K the tangent of the law; Galerkin estimate on a divergence-free basis
                   psi_k = phi^2 L_i L_j (Legendre in the bounding box)            [estimate]
kantorovich        Newtonian law, any theta (Thm 9.4): if 8 rho c_b ||r|| < sigma^2 ... in the form
                       sigma ||beta|| - rho c_b ||beta||^2 <= ||r||,
                   a unique solution lies within rho_minus of v and no other within rho_plus.
continuation       certified Reynolds continuation (Thm B6): train at increasing rho with warm starts.

Labels: [quadrature] numbers come from the deterministic rule; [estimate] numbers come from a Galerkin
eigenvalue computation and are not verified lower bounds; the Kantorovich statement inherits that label.
"""
import math
import numpy as np
import torch

from .solver import d1, DT


# ------------------------------------------------------------------ residual of the constitutive law
def _stress_at(law, e11, e12):
    """S(eps) components (S11, S12) and the yield-set radius at plugs, for eps = [[e11, e12], [e12, -e11]]"""
    ne = torch.sqrt(e11*e11 + e12*e12)                 # |eps| / sqrt2
    gd = 2*ne
    tau = law.dF(gd)
    safe = torch.where(ne > 0, ne, torch.ones_like(ne))
    return tau*e11/safe, tau*e12/safe, ne, tau


def residual_density(S, P):
    """r^2 at points P, r = |m - S_a| (Frobenius norm of 2x2 deviatoric tensors: |X|^2 = 2(X11^2 + X12^2)).
    S_a is the point of dPhi(eps(v)) nearest to m: S(eps(v)) where eps(v) != 0, and the projection
    of m onto the ball |S| <= sqrt2 tau_y (tau_y = F'(0)) where eps(v) = 0."""
    f = S.evaluate(P, keys=('e11', 'e12', 'm11', 'm12', 'taum'))
    law = S.law
    e11, e12 = torch.tensor(f['e11'], dtype=DT), torch.tensor(f['e12'], dtype=DT)
    s11, s12, ne, _ = _stress_at(law, e11, e12)
    m11, m12 = torch.tensor(f['m11'], dtype=DT), torch.tensor(f['m12'], dtype=DT)
    r2 = 2*((m11 - s11)**2 + (m12 - s12)**2)
    ty = float(law.dF(torch.zeros(1, dtype=DT)))
    plug = ne == 0
    if bool(plug.any()):
        tm = torch.tensor(f['taum'], dtype=DT)
        r2 = torch.where(plug, 2*(tm - ty).clamp_min(0)**2, r2)
    return r2.numpy()


def residual_norm(S, h=None):
    """||r||_{L2} on the two deterministic rules: fine value + |fine - coarse|   [quadrature]"""
    x0, x1, y0, y1 = S.dom.bbox
    if h is None: h = min(x1 - x0, y1 - y0)/40
    vals = []
    for hh, ng in ((h, 24), (2*h, 12)):
        R = S.rule(hh, ng)
        vals.append(float((residual_density(S, R.P)*R.W).sum()))
    return math.sqrt(vals[0] + abs(vals[0] - vals[1]))


def hybrid_bound(S, theta, r_norm=None):
    """inertial notes Thm 9.1 (Y = empty): laws with a floor, theta < 2.
    returns dict(ok, bound) with ||eps(u - v)|| <= bound for every weak solution u."""
    nu = S.law.floor
    if theta is None or nu <= 0 or theta >= 2:
        return dict(ok=False, reason=('no floor' if nu <= 0 else 'theta >= 2' if theta is not None else 'no theta'))
    r = residual_norm(S) if r_norm is None else r_norm
    return dict(ok=True, r_norm=r, bound=r/(nu*(2 - theta)), theta=theta)


# ------------------------------------------------------------------ Oseen inf-sup constant
def _legendre(n, t):
    """P_0..P_{n-1} and first two derivatives at t in [-1, 1] (numpy arrays (n, len(t)))"""
    from numpy.polynomial import legendre as L
    P = np.zeros((n, len(t))); D1 = np.zeros_like(P); D2 = np.zeros_like(P)
    for k in range(n):
        c = np.zeros(k + 1); c[k] = 1
        P[k] = L.legval(t, c); D1[k] = L.legval(t, L.legder(c)); D2[k] = L.legval(t, L.legder(c, 2))
    return P, D1, D2


def _phi_derivs(dom, P):
    X = torch.tensor(P, dtype=DT, requires_grad=True)
    ph = dom.phi(X[:, 0], X[:, 1])
    g = d1(ph, X); gx = d1(g[:, 0], X); gy = d1(g[:, 1], X)
    out = [ph, g[:, 0], g[:, 1], gx[:, 0], gx[:, 1], gy[:, 1]]
    return [o.detach().numpy() for o in out]


def oseen_infsup(S, K=10, h=None, with_inertia=True, chunk=4000):
    """Galerkin estimate of sigma = inf_beta sup_w <O beta, w>/(||eps beta|| ||eps w||) at the network v.
    Smooth laws only (the tangent K is undefined at plugs of yield-stress laws).   [estimate]
    The matrices are accumulated over the coarse deterministic rule in chunks of points."""
    law = S.law
    if law.yield_stress > 0:
        raise ValueError("oseen_infsup: the tangent of a yield-stress law is undefined at plugs")
    x0, x1, y0, y1 = S.dom.bbox
    if h is None: h = min(x1 - x0, y1 - y0)/20
    R = S.rule(h, 12); P_all, W_all = R.P, R.W
    sx, sy = 2/(x1 - x0), 2/(y1 - y0)
    n = K*K
    Gram = np.zeros((n, n)); A = np.zeros((n, n))
    rho = S.rho if with_inertia else 0.0
    for c0 in range(0, len(P_all), chunk):
        P, W = P_all[c0:c0 + chunk], W_all[c0:c0 + chunk]; N = len(P)
        xi = 2*(P[:, 0] - x0)/(x1 - x0) - 1; eta = 2*(P[:, 1] - y0)/(y1 - y0) - 1
        Lx, Lx1, Lx2 = _legendre(K, xi); Ly, Ly1, Ly2 = _legendre(K, eta)
        ph, px, py, pxx, pxy, pyy = _phi_derivs(S.dom, P)
        W1 = np.empty((n, N)); W2 = np.empty((n, N)); G = np.empty((4, n, N))    # G[ij] = d_j w_i
        f2 = ph*ph
        for i in range(K):
            for j in range(K):
                k = i*K + j
                q = Lx[i]*Ly[j]; qx = sx*Lx1[i]*Ly[j]; qy = sy*Lx[i]*Ly1[j]
                qxx = sx*sx*Lx2[i]*Ly[j]; qyy = sy*sy*Lx[i]*Ly2[j]; qxy = sx*sy*Lx1[i]*Ly1[j]
                ps_x = 2*ph*px*q + f2*qx; ps_y = 2*ph*py*q + f2*qy
                ps_xx = 2*(px*px + ph*pxx)*q + 4*ph*px*qx + f2*qxx
                ps_yy = 2*(py*py + ph*pyy)*q + 4*ph*py*qy + f2*qyy
                ps_xy = 2*(px*py + ph*pxy)*q + 2*ph*px*qy + 2*ph*py*qx + f2*qxy
                W1[k], W2[k] = ps_y, -ps_x
                G[0, k], G[1, k], G[2, k], G[3, k] = ps_xy, ps_yy, -ps_xx, -ps_xy
        e11, e12 = G[0], 0.5*(G[1] + G[2])
        Gram += (2*e11*W) @ e11.T + (2*e12*W) @ e12.T
        # tangent of the law at eps(v):  K[H,H'] = 2F''(Ah:H)(Ah:H') + (2F'/gd)(H:H' - (Ah:H)(Ah:H'))
        Xv = torch.tensor(P, dtype=DT, requires_grad=True)
        f = S.fields(Xv, smooth=0.0, need_dual=False)
        gu = d1(f['u'], Xv); gv = d1(f['v'], Xv)
        v1, v2 = f['u'].detach().numpy(), f['v'].detach().numpy()
        a11, a12 = gu[:, 0].detach().numpy(), gu[:, 1].detach().numpy()
        a21, a22 = gv[:, 0].detach().numpy(), gv[:, 1].detach().numpy()
        ve11, ve12 = f['e11'].detach().numpy(), f['e12'].detach().numpy()
        ne = np.sqrt(ve11**2 + ve12**2); gd = 2*ne
        gdt = torch.tensor(np.maximum(gd, 1e-300), dtype=DT)
        Fpp = law.d2F(gdt).numpy(); Fp_over = (law.dF(gdt)/gdt).numpy()
        small = gd < 1e-12
        Fp_over = np.where(small, Fpp, Fp_over)
        ah11 = np.where(small, 0.0, ve11/np.maximum(ne, 1e-300)/math.sqrt(2))
        ah12 = np.where(small, 0.0, ve12/np.maximum(ne, 1e-300)/math.sqrt(2))
        proj = 2*(ah11*e11 + ah12*e12)                       # Ah:eps(w), Ah = eps(v)/|eps(v)|
        A += ((2*e11*2*Fp_over*W) @ e11.T + (2*e12*2*Fp_over*W) @ e12.T
              + (proj*2*(Fpp - Fp_over)*W) @ proj.T)
        if rho:
            conv1 = ((v1*G[0] + v2*G[1])*W) @ W1.T + ((v1*G[2] + v2*G[3])*W) @ W2.T   # [l, k] = b(v, b_l, w_k)
            conv2 = ((W1*a11 + W2*a12)*W) @ W1.T + ((W1*a21 + W2*a22)*W) @ W2.T       # [l, k] = b(b_l, v, w_k)
            A += rho*(conv1 + conv2).T
        del W1, W2, G
    ev, Q = np.linalg.eigh(Gram)
    keep = ev > ev.max()*1e-12
    M = Q[:, keep]/np.sqrt(ev[keep])
    sv = np.linalg.svd(M.T @ A @ M, compute_uv=False)
    return dict(sigma=float(sv.min()), basis=int(keep.sum()), K=K, n_points=len(P_all))


def ladyzhenskaya_cb(dom):
    """c_b with |b(beta, beta, w)| <= c_b ||eps beta||^2 ||eps w|| on H^1_0 (2D):
    c_b = sqrt2 c4, c4 = sqrt2 L/pi (inertial notes, Lemma 8.3(c)), L = largest chord length in one
    direction, bounded by the smaller side of the bounding box"""
    x0, x1, y0, y1 = dom.bbox
    L = min(x1 - x0, y1 - y0)
    return math.sqrt(2)*math.sqrt(2)*L/math.pi


def kantorovich(S, sigma, r_norm=None):
    """Newtonian law (inertial notes, Thm 9.4), ||.|| = ||eps(.)||:
    the error equation O beta + rho b(beta, beta, .) = -R with ||R|| <= ||r|| gives, if
    4 rho c_b ||r|| < sigma^2, a unique solution with ||eps(u - v)|| <= rho_minus and none other
    with ||eps(u - v)|| < rho_plus."""
    if S.law.__class__.__name__ != 'Newtonian':
        return dict(ok=False, reason='Kantorovich form implemented for the Newtonian law only')
    r = residual_norm(S) if r_norm is None else r_norm
    cb = ladyzhenskaya_cb(S.dom); rho = S.rho
    if rho == 0:
        return dict(ok=True, r_norm=r, cb=cb, rho_minus=r/sigma, rho_plus=math.inf, sigma=sigma)
    disc = sigma**2 - 4*rho*cb*r
    if disc <= 0:
        return dict(ok=False, r_norm=r, cb=cb, sigma=sigma, need=sigma**2/(4*rho*cb),
                    reason=f'needs ||r|| < sigma^2/(4 rho c_b) = {sigma**2/(4*rho*cb):.3e}, have {r:.3e}')
    return dict(ok=True, r_norm=r, cb=cb, sigma=sigma, rho_minus=(sigma - math.sqrt(disc))/(2*rho*cb),
                rho_plus=(sigma + math.sqrt(disc))/(2*rho*cb))


def certify_inertia(res, K=10, verbose=True):
    """all inertial statements available for a trained Result; stored in res.inertia"""
    S = res.solver
    out = dict(r_norm=residual_norm(S))
    out['hybrid'] = hybrid_bound(S, res.theta, out['r_norm'])
    if S.law.yield_stress == 0:
        try:
            out['sigma'] = oseen_infsup(S, K=K)
            out['kantorovich'] = kantorovich(S, out['sigma']['sigma'], out['r_norm'])
        except Exception as ex:
            out['sigma_error'] = str(ex)
    res.inertia = out
    if verbose: print(inertia_summary(res))
    return out


def inertia_summary(res):
    o = getattr(res, 'inertia', None)
    if o is None: return ""
    L = [f"  [quadrature] constitutive residual ||m - S(eps v)|| = {o['r_norm']:.4e}"]
    h = o['hybrid']
    if h['ok']:
        L.append(f"  STATUS       : theta = {h['theta']:.4f} < 2: every weak solution satisfies "
                 f"||eps(u - v)|| <= ||r||/(nu_*(2 - theta)) = {h['bound']:.4e}   (Thm 9.1)")
    else:
        L.append(f"  hybrid bound (Thm 9.1) not available: {h['reason']}")
    if 'sigma' in o:
        k = o['kantorovich']
        L.append(f"  [estimate]   Oseen inf-sup sigma = {o['sigma']['sigma']:.4e} (Galerkin, {o['sigma']['basis']} functions)")
        if k['ok']:
            L.append(f"  STATUS       : Kantorovich (Thm 9.4): a unique solution with ||eps(u - v)|| <= {k['rho_minus']:.4e}, "
                     f"no other within {k['rho_plus']:.4e}   [inherits the estimate label of sigma]")
        else:
            L.append(f"  Kantorovich (Thm 9.4) not satisfied: {k['reason']}")
    return "\n".join(L)


def continuation(make_problem, rhos, solve_kwargs=None, verbose=True):
    """certified Reynolds continuation (Thm B6): make_problem(rho) -> (domain, law, bcs); the network of
    each step warm-starts the next (the Aequa pair is admissible for every rho, Lemma B1).
    Returns the list of Results, each with its inertial certificate."""
    from .api import solve
    solve_kwargs = dict(solve_kwargs or {})
    out, prev = [], None
    for rho in rhos:
        dom, law, bcs = make_problem(rho)
        res = solve(dom, law, bcs, rho=rho, warm_start=prev, verbose=False, **solve_kwargs)
        if rho > 0: certify_inertia(res, verbose=False)
        if verbose:
            line = f"rho = {rho:g}: G = {res.G:.3e}"
            if rho > 0:
                h, k = res.inertia['hybrid'], res.inertia.get('kantorovich', {})
                line += f", theta = {res.theta}" if res.theta is not None else ""
                line += f", hybrid bound {h['bound']:.3e}" if h['ok'] else ""
                line += f", Kantorovich radius {k['rho_minus']:.3e}" if k.get('ok') else ""
            print(line, flush=True)
        out.append(res); prev = res
    return out
