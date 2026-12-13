"""Data alarm (adjoint, second-order bound) on Poiseuille flow in (0, 4) x (-1, 1), mu = 1.
Data: window averages over 4 x 5 squares (side 0.2). Scenarios:
  clean     exact data, true model            -> true M(u) = 0, no alarm allowed
  corrupt   5% bump added in a few windows   -> true M(u) = size of the corruption, alarm expected
  wrong     exact data, model inflow 5% high -> true M(u) = 0.05 x data norm, alarm expected
The certified lower bound must never exceed the true M(u)."""
import json, math, sys, time
import numpy as np
import aequa as aq
from aequa.inverse import data_alarm, _window_rule

it = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
NET = dict(width=32, depth=3)
dom = aq.channel(4.0, 2.0)
xs, ys = np.meshgrid(np.linspace(0.8, 3.2, 4), np.linspace(-0.7, 0.7, 5), indexing='ij')
pts = np.c_[xs.ravel(), ys.ravel()]; side = 0.2
Q, ww = _window_rule(pts, side)
exact = lambda x, y: 1.5*(1 - y**2)
avg_exact = (exact(Q[..., 0], Q[..., 1])*ww).sum(1)
clean = np.c_[avg_exact, 0*avg_exact]
A = side**2
norm = math.sqrt(A*(clean**2).sum())
delta = 0.01*norm
corrupt = clean.copy(); sel = (pts[:, 0] > 2.0) & (pts[:, 1] > 0); corrupt[sel, 0] *= 1.05
M_true = {'clean': 0.0, 'corrupt': math.sqrt(A*((corrupt - clean)**2).sum()), 'wrong': 0.05*norm}
law = aq.Newtonian(1.0)
def bcs_for(mean):
    p = aq.poiseuille_profile(-1.0, 1.0, mean)
    return {'inlet': aq.Profile(p, (1, 0)), 'outlet': aq.Profile(p, (1, 0)), 'wall': aq.NoSlip()}
out = {}
t0 = time.time()
fwd = aq.solve(dom, law, bcs_for(1.0), iters=it, lbfgs=150, verbose=False, **NET)
for name, data, bcs, f in (('clean', clean, bcs_for(1.0), fwd), ('corrupt', corrupt, bcs_for(1.0), fwd),
                           ('wrong', clean, bcs_for(1.05), None)):
    print(f"--- {name}   [{time.time() - t0:.0f}s]", flush=True)
    r = data_alarm(dom, law, bcs, pts, data, side, delta=delta, forward=f, iters=it, adj_iters=it, lbfgs=150, **NET)
    out[name] = dict(M_v=r.M_v, M_lower=r.M_lower, M_upper=r.M_upper, M_true=M_true[name], delta=delta,
                     G_v=r.G_v, G_z=r.G_z, c=r.c, verdict=r.verdict, holds=r.M_lower <= M_true[name] + 1e-12)
    print(name, out[name], flush=True)
json.dump(out, open(f'benchmarks/results/b6_data_alarm_{it}.json', 'w'), indent=1)
