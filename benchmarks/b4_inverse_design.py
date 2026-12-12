"""Inverse-problem design study: how wide is the certified misfit interval, and does it separate a
wrong yield stress from the true one?  Long channel (0, 8) x (-1, 1), parabolic inlet/outlet (law
independent), HB-solvent truth K = 1, n = 0.5, tau_y = 0.3, eta_inf = 0.1; data windows in the
developed middle region x in [3, 5]. Forward solves at tau_y = 0.3 (truth) and 1.2 (wrong)."""
import json, math, sys, time
import numpy as np
import aequa as aq
from aequa.inverse import misfit, _cert_bound

iters = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
width = int(sys.argv[2]) if len(sys.argv) > 2 else 48
L, H = 8.0, 2.0
dom = aq.channel(L, H)
par = aq.poiseuille_profile(-1.0, 1.0, 1.0)
bcs = {'inlet': aq.Profile(par, (1, 0)), 'outlet': aq.Profile(par, (1, 0)), 'wall': aq.NoSlip()}
xs, ys = np.meshgrid(np.linspace(3.2, 4.8, 4), np.linspace(-0.75, 0.75, 6), indexing='ij')
pts = np.c_[xs.ravel(), ys.ravel()]; side = 0.2
# data: developed truth profile (the middle of an 8-long channel is developed to ~1e-3; this is checked
# below against the forward solve at the true parameters)
truth = aq.HerschelBulkleySolvent(1.0, 0.5, 0.3, 0.1)
D = aq.Developed(truth, -1.0, 1.0, 1.0)
g, w = np.polynomial.legendre.leggauss(8)
avg = np.array([(w*D.speed(y + 0.5*side*g)).sum()/2 for y in pts[:, 1]])
vals = np.c_[avg, 0*avg]
CF = math.sqrt(2)*H/math.pi
out = {}
prev = None
for ty in (0.3, 1.2):
    t0 = time.time()
    law = aq.HerschelBulkleySolvent(1.0, 0.5, ty, 0.1)
    res = aq.solve(dom, law, bcs, iters=iters, lbfgs=300, width=width, depth=4, verbose=False, warm_start=None)
    B_v, lab = _cert_bound(res, law, 0.0)
    M = misfit(res.solver, pts, vals, side)
    out[ty] = dict(G=res.G, B_v=B_v, M=M, lo=max(0, M - CF*B_v), hi=M + CF*B_v, time=time.time() - t0)
    print(ty, out[ty], flush=True)
json.dump(out, open(f'benchmarks/results/b4_inverse_design_{iters}_{width}.json', 'w'), indent=1)
