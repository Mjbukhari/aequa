"""B3b: Kovasznay flow, round 2.

modes
  direct RE SEED ITERS     Aequa trained directly at RE
  cont   SEED ITERS_STAGE  Aequa with Reynolds continuation 5 -> 10 -> 20 -> 40 (reports at 20 and 40)
  pinn   RE SEED ITERS     PINN-hard (exact velocity + pressure net, strong Navier-Stokes residual)

For every Aequa result the Newtonian Kantorovich certificate (notes, Thm 9.4) is evaluated:
    sigma  = inf-sup constant of the Oseen operator at the network, ||.||_V = ||eps(.)||
             (Galerkin estimate on a 12x12 bubble-polynomial divergence-free basis: NOT a verified bound)
    c_b    = sqrt2 * c4,  c4 = sqrt2 L/pi (Lemma 8.3(c)), L = 1 (shortest chord direction of the box)
    if 8 rho c_b sqrt(nu G) < sigma^2:  ||eps(u - v)|| <= rho_minus  and the solution is unique within rho_plus.
"""
import sys, math, time, json
import numpy as np
import torch
import aequa as aq
from aequa.solver import Solver, d1, DT
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from baselines import HardPINN

torch.set_num_threads(2)
W_, D_ = 32, 3
XA, XB, YA, YB = -0.5, 1.0, -0.5, 0.5
RESDIR = __file__.rsplit('/', 1)[0] + '/results/'


def lam_of(Re): return Re/2 - math.sqrt(Re**2/4 + 4*math.pi**2)


def exact(x, y, Re):
    lam = lam_of(Re)
    ex = np.exp(lam*x); c, s = np.cos(2*math.pi*y), np.sin(2*math.pi*y)
    u = 1 - ex*c; v = lam/(2*math.pi)*ex*s
    ux = -lam*ex*c; uy = 2*math.pi*ex*s; vx = lam**2/(2*math.pi)*ex*s
    return u, v, ux, 0.5*(uy + vx)


def bc_for(Re):
    def bc(x, y):
        if torch.is_tensor(x):
            u, v, _, _ = exact(x.detach().numpy(), y.detach().numpy(), Re)
            return torch.as_tensor(u, dtype=x.dtype), torch.as_tensor(v, dtype=x.dtype)
        u, v, _, _ = exact(np.asarray(x), np.asarray(y), Re); return u, v
    return aq.Velocity(bc)


def make_dom(Re):
    dom = aq.Domain([(XA, YA), (XB, YA), (XB, YB), (XA, YB)], ['bd']*4)
    dom.set_bc({'bd': bc_for(Re)})
    return dom


def errors(P, Wq, f, Re):
    ue, ve, a, b = exact(P[:, 0], P[:, 1], Re)
    l2 = math.sqrt(np.sum(Wq*((f['u'] - ue)**2 + (f['v'] - ve)**2))/np.sum(Wq*(ue**2 + ve**2)))
    d2 = np.sum(Wq*2*((f['e11'] - a)**2 + (f['e12'] - b)**2))
    en = math.sqrt(d2/np.sum(Wq*2*(a**2 + b**2)))
    return l2, en, math.sqrt(d2)              # rel L2, rel energy, ||eps(u - v)||


# ------------------------------------------------------------------ Oseen inf-sup (Galerkin estimate)
def _bubbles(K):
    """g_k(t) = t^2 (1-t)^2 P_k(2t-1) as numpy polynomials in t, k < K"""
    from numpy.polynomial import Polynomial as Pn, Legendre
    out = []
    for k in range(K):
        Pk = Legendre.basis(k).convert(kind=Pn)
        out.append(Pn([0, 0, 1])*Pn([1, -1])**2*Pk(Pn([-1, 2])))
    return out


def sigma_estimate(S, Re, K=12, nq=48):
    nu, rho = 1.0/Re, 1.0
    gx, wx = np.polynomial.legendre.leggauss(nq)
    hx, hy = XB - XA, YB - YA
    t = 0.5*(gx + 1); xs = XA + hx*t; ys = YA + hy*t
    X, Y = np.meshgrid(xs, ys, indexing='ij'); WW = np.outer(wx, wx)*hx*hy/4
    # network velocity and its gradient
    P = torch.tensor(np.c_[X.ravel(), Y.ravel()], dtype=DT, requires_grad=True)
    f = S.fields(P, need_dual=False)
    gu = d1(f['u'], P); gv = d1(f['v'], P)
    v1, v2 = f['u'].detach().numpy(), f['v'].detach().numpy()
    Gv = np.stack([gu.detach().numpy(), gv.detach().numpy()], 1)   # Gv[:, i, j] = d_j v_i
    gb = _bubbles(K)
    T = [[g.deriv(m)(t)/(hx**m) for m in range(3)] for g in gb]      # x-direction, derivs 0..2
    U = [[g.deriv(m)(t)/(hy**m) for m in range(3)] for g in gb]
    n = K*K
    # psi_ij = g_i(x) g_j(y);  w = (psi_y, -psi_x)
    W1 = np.zeros((n, nq*nq)); W2 = np.zeros_like(W1)
    G11 = np.zeros_like(W1); G12 = np.zeros_like(W1); G21 = np.zeros_like(W1); G22 = np.zeros_like(W1)
    idx = 0
    for i in range(K):
        for j in range(K):
            p_y = np.outer(T[i][0], U[j][1]).ravel(); p_x = np.outer(T[i][1], U[j][0]).ravel()
            p_xy = np.outer(T[i][1], U[j][1]).ravel(); p_xx = np.outer(T[i][2], U[j][0]).ravel()
            p_yy = np.outer(T[i][0], U[j][2]).ravel()
            W1[idx], W2[idx] = p_y, -p_x
            G11[idx], G12[idx], G21[idx], G22[idx] = p_xy, p_yy, -p_xx, -p_xy      # d_j w_i
            idx += 1
    wq = WW.ravel()
    e11, e12 = G11, 0.5*(G12 + G21)
    Gram = (2*e11*wq) @ e11.T + (2*e12*wq) @ e12.T
    visc = 2*nu*Gram
    # b(v, beta, w) = int (v . grad) beta . w ;  b(beta, v, w) = int (beta . grad) v . w
    conv1 = ((v1*G11 + v2*G12)*wq) @ W1.T + ((v1*G21 + v2*G22)*wq) @ W2.T       # [l, k] = b(v, beta_l, w_k)
    a11, a12, a21, a22 = Gv[:, 0, 0], Gv[:, 0, 1], Gv[:, 1, 0], Gv[:, 1, 1]
    conv2 = ((W1*a11 + W2*a12)*wq) @ W1.T + ((W1*a21 + W2*a22)*wq) @ W2.T       # [l, k] = b(beta_l, v, w_k)
    A = visc + rho*(conv1 + conv2).T                                            # A[k, l] = <O beta_l, w_k>
    ev, Q = np.linalg.eigh(Gram)
    keep = ev > ev.max()*1e-13
    Gm = Q[:, keep]/np.sqrt(ev[keep])
    sv = np.linalg.svd(Gm.T @ A @ Gm, compute_uv=False)
    return float(sv.min()), int(keep.sum())


def kantorovich(sigma, G, Re):
    nu, rho = 1.0/Re, 1.0
    cb = math.sqrt(2)*math.sqrt(2)*1.0/math.pi
    disc = sigma**2 - 8*rho*cb*math.sqrt(nu*G)
    if disc <= 0: return dict(cb=cb, ok=False)
    return dict(cb=cb, ok=True, rho_minus=(sigma - math.sqrt(disc))/(2*rho*cb),
                rho_plus=(sigma + math.sqrt(disc))/(2*rho*cb))


def report_aequa(res, Re, t, tag):
    S = res.solver
    P, Wq = S.quadrature()
    f = S.evaluate(P, keys=('u', 'v', 'e11', 'e12'))
    l2, en, eabs = errors(P, Wq, f, Re)
    sig, nb = sigma_estimate(S, Re)
    kz = kantorovich(sig, res.G, Re)
    return dict(method='aequa', tag=tag, Re=Re, time=t, rel_L2=l2, rel_energy=en, G=res.G,
                true_eps_err=eabs, sigma_est=sig, basis=nb, **kz)


def run_direct(Re, seed, iters):
    t0 = time.time()
    res = aq.solve(make_dom(Re), aq.Newtonian(mu=1/Re), {'bd': bc_for(Re)}, rho=1.0, iters=iters, lbfgs=100,
                   width=W_, depth=D_, verbose=False, theta=False, seed=seed)
    return [report_aequa(res, Re, time.time() - t0, f'direct_s{seed}')]


def run_cont(seed, iters):
    out, prev, t0 = [], None, time.time()
    for Re in (5.0, 10.0, 20.0, 40.0):
        prev = aq.solve(make_dom(Re), aq.Newtonian(mu=1/Re), {'bd': bc_for(Re)}, rho=1.0, iters=iters, lbfgs=50,
                        width=W_, depth=D_, verbose=False, theta=False, seed=seed, warm_start=prev)
        if Re >= 20: out.append(report_aequa(prev, Re, time.time() - t0, f'cont_s{seed}'))
    return out


def run_pinn(Re, seed, iters):
    class HardPINN_NS(HardPINN):
        def loss(self, X, w):
            S = self.S
            f = S.fields(X, smooth=S.smooth, need_dual=False)
            u, v, a, b = f['u'], f['v'], f['e11'], f['e12']
            gd = 2*torch.sqrt(a*a + b*b + (S.smooth*S.Us/S.Ls)**2)
            eta = S.law.dF(gd)/gd
            t11, t12 = 2*eta*a, 2*eta*b
            p = S.Ss*self.pnet(torch.stack([(X[:, 0] - S.cx)/S.Ls, (X[:, 1] - S.cy)/S.Ls], -1))
            gp = d1(p, X); gu = d1(u, X); gv = d1(v, X); g11 = d1(t11, X); g12 = d1(t12, X)
            r1 = g11[:, 0] + g12[:, 1] - gp[:, 0] - (u*gu[:, 0] + v*gu[:, 1])
            r2 = g12[:, 0] - g11[:, 1] - gp[:, 1] - (u*gv[:, 0] + v*gv[:, 1])
            return (w*(r1**2 + r2**2)).sum()/w.sum()
    S2 = Solver(make_dom(Re), aq.Newtonian(mu=1/Re), rho=1.0, width=W_, depth=D_, seed=seed)
    hp = HardPINN_NS(S2, width=W_, depth=D_, seed=seed).train(iters, lbfgs=100, n=1536)
    P, Wq = S2.quadrature()
    f = S2.evaluate(P, keys=('u', 'v', 'e11', 'e12'))
    l2, en, eabs = errors(P, Wq, f, Re)
    return [dict(method='pinn_hard', tag=f's{seed}', Re=Re, time=hp.time, rel_L2=l2, rel_energy=en, true_eps_err=eabs)]


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'direct':
        Re, seed, iters = float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); out = run_direct(Re, seed, iters)
        name = f'b3b_direct_Re{int(Re)}_s{seed}'
    elif mode == 'cont':
        seed, iters = int(sys.argv[2]), int(sys.argv[3]); out = run_cont(seed, iters); name = f'b3b_cont_s{seed}'
    else:
        Re, seed, iters = float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); out = run_pinn(Re, seed, iters)
        name = f'b3b_pinn_Re{int(Re)}_s{seed}'
    print(json.dumps(out, indent=1, default=float), flush=True)
    with open(RESDIR + name + '.json', 'w') as fh:
        json.dump(out, fh, indent=1, default=float)
