"""B3: inertia test on Kovasznay flow (exact steady Navier-Stokes solution).

Aequa (gap loss, exact v and exact m, rho = 1, mu = 1/Re) against PINN-hard (the same exactly
admissible velocity + a pressure network, strong-form Navier-Stokes residual), same networks,
same optimiser schedule. Errors are measured against the exact solution on Aequa's quadrature rule.

usage: python b3_kovasznay.py RE [ITERS] [LBFGS]
"""
import sys, math, time, json
import numpy as np
import torch
import aequa as aq
from aequa.solver import Solver, d1, DT
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from baselines import HardPINN

Re = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
ITERS = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
LBFGS = int(sys.argv[3]) if len(sys.argv) > 3 else 100
W, D = 32, 3
torch.set_num_threads(2)

lam = Re/2 - math.sqrt(Re**2/4 + 4*math.pi**2)


def exact(x, y):
    ex = np.exp(lam*x); c, s = np.cos(2*math.pi*y), np.sin(2*math.pi*y)
    u = 1 - ex*c; v = lam/(2*math.pi)*ex*s
    ux = -lam*ex*c; uy = 2*math.pi*ex*s
    vx = lam**2/(2*math.pi)*ex*s; vy = lam*ex*c
    return u, v, ux, 0.5*(uy + vx)          # u, v, eps11, eps12


def bc(x, y):
    xx, yy = (x.detach().numpy() if torch.is_tensor(x) else x), (y.detach().numpy() if torch.is_tensor(y) else y)
    u, v, _, _ = exact(np.asarray(xx), np.asarray(yy))
    if torch.is_tensor(x):
        return torch.as_tensor(u, dtype=x.dtype), torch.as_tensor(v, dtype=x.dtype)
    return u, v


def errors(P, Wq, u, v, e11, e12):
    ue, ve, a, b = exact(P[:, 0], P[:, 1])
    l2 = math.sqrt(np.sum(Wq*((u - ue)**2 + (v - ve)**2))/np.sum(Wq*(ue**2 + ve**2)))
    en = math.sqrt(np.sum(Wq*((e11 - a)**2 + (e12 - b)**2))/np.sum(Wq*(a**2 + b**2)))
    abs_eps2 = np.sum(Wq*2*((e11 - a)**2 + (e12 - b)**2))      # ||eps(u-v)||^2 (eps22 = -eps11)
    return l2, en, abs_eps2


def make_dom():
    dom = aq.Domain([(-0.5, -0.5), (1.0, -0.5), (1.0, 0.5), (-0.5, 0.5)], ['bd']*4)
    dom.set_bc({'bd': aq.Velocity(bc)})
    return dom


law = aq.Newtonian(mu=1.0/Re)
out = dict(Re=Re, iters=ITERS, lbfgs=LBFGS, width=W, depth=D)

# ---------------- Aequa
t0 = time.time()
res = aq.solve(make_dom(), law, {'bd': aq.Velocity(bc)}, rho=1.0, iters=ITERS, lbfgs=LBFGS,
               width=W, depth=D, verbose=False, theta=True)
tA = time.time() - t0
S = res.solver
P, Wq = S.quadrature()
f = S.evaluate(P, keys=('u', 'v', 'e11', 'e12'))
l2, en, eps2 = errors(P, Wq, f['u'], f['v'], f['e11'], f['e12'])
th = res.theta
nu = law.floor
out['aequa'] = dict(time=tA, rel_L2=l2, rel_energy=en, G=res.G, theta=th, nu_floor=nu,
                    true_nu_eps2=nu*eps2,
                    bound=(res.G/(1 - th) if (th is not None and th < 1) else None))

# ---------------- PINN-hard with the Navier-Stokes residual
class HardPINN_NS(HardPINN):
    def loss(self, X, w):
        S = self.S
        f = S.fields(X, smooth=S.smooth, need_dual=False)
        u, v, a, b = f['u'], f['v'], f['e11'], f['e12']
        gd = 2*torch.sqrt(a*a + b*b + (S.smooth*S.Us/S.Ls)**2)
        eta = S.law.dF(gd)/gd
        t11, t12 = 2*eta*a, 2*eta*b
        p = S.Ss*self.pnet(torch.stack([(X[:, 0] - S.cx)/S.Ls, (X[:, 1] - S.cy)/S.Ls], -1))
        gp = d1(p, X); gu = d1(u, X); gv = d1(v, X)
        g11 = d1(t11, X); g12 = d1(t12, X)
        r1 = g11[:, 0] + g12[:, 1] - gp[:, 0] - (u*gu[:, 0] + v*gu[:, 1])
        r2 = g12[:, 0] - g11[:, 1] - gp[:, 1] - (u*gv[:, 0] + v*gv[:, 1])
        return (w*(r1**2 + r2**2)).sum()/w.sum()

S2 = Solver(make_dom(), law, rho=1.0, width=W, depth=D, seed=0)
hp = HardPINN_NS(S2, width=W, depth=D).train(ITERS, lbfgs=LBFGS, n=1536)
f2 = S2.evaluate(P, keys=('u', 'v', 'e11', 'e12'))
l2b, enb, _ = errors(P, Wq, f2['u'], f2['v'], f2['e11'], f2['e12'])
out['pinn_hard'] = dict(time=hp.time, rel_L2=l2b, rel_energy=enb)

print(json.dumps(out, indent=1, default=float))
with open(__file__.rsplit('/', 1)[0] + f'/results/b3_kovasznay_Re{int(Re)}.json', 'w') as fh:
    json.dump(out, fh, indent=1, default=float)
