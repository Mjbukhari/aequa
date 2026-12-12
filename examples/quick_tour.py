"""A quick tour of Aequa: every tool in one script, each step a few lines.

    python examples/quick_tour.py            # full budget (GPU recommended)
    AEQUA_FAST=1 python examples/quick_tour.py   # small budget, a few minutes on a laptop CPU

Each step prints what is certified. Numbers from the fast budget are loose; the bounds still hold.
"""
import os
import time
import numpy as np
import aequa as aq

FAST = os.environ.get('AEQUA_FAST', '0') == '1'
IT = 600 if FAST else 4000                     # Adam iterations per solve
NET = dict(width=24, depth=3) if FAST else dict(width=48, depth=4)
LB = 50 if FAST else 300                       # L-BFGS iterations
t_start = time.time()


def step(title):
    print("\n" + "=" * 78 + f"\n{title}   [{time.time() - t_start:.0f}s]\n" + "=" * 78, flush=True)


# 1. Forward solve with a guaranteed error bound -------------------------------------------
step("1. Herschel-Bulkley fluid in a channel: solve and certify")
law = aq.HerschelBulkleySolvent(K=1.0, n=0.5, tau_y=0.3, eta_inf=0.1)
dom = aq.channel(4.0, 2.0)
inflow = aq.developed_profile(law, -1.0, 1.0, mean_speed=1.0)
bcs = {'inlet': aq.Profile(inflow, (1, 0)), 'outlet': aq.Profile(inflow, (1, 0)), 'wall': aq.NoSlip()}
res = aq.solve(dom, law, bcs, iters=IT, lbfgs=LB, verbose=False, **NET)
print(res.summary())

# 2. Inertia: the same call with a density ---------------------------------------------------
step("2. Newtonian flow with inertia (rho > 0): inertial certificates")
dom2 = aq.channel(3.0, 2.0)
par = aq.poiseuille_profile(-1.0, 1.0, 1.0)
bcs2 = {'inlet': aq.Profile(par, (1, 0)), 'outlet': aq.Profile(par, (1, 0)), 'wall': aq.NoSlip()}
res2 = aq.solve(dom2, aq.Newtonian(1.0), bcs2, rho=2.0, iters=IT, lbfgs=LB, verbose=False, **NET)
print(res2.summary())

# 3. Check a velocity field that came from somewhere else ------------------------------------
step("3. aq.check: certify an external field (here: exact Poiseuille + a 5% error)")
def external_field(x, y):                       # e.g. read from a CFD export and interpolated
    u = 1.5*(1 - y**2) + 0.05*np.sin(np.pi*x/3.0)*np.cos(np.pi*y/2)
    return u, 0*u
out = aq.check(dom2, aq.Newtonian(1.0), bcs2, external_field,
               fit_iters=IT, dual_iters=IT, lbfgs=LB, verbose=False, **NET)
print(out.summary())

# 4. Corners: what every vertex of a geometry means for the certificate ----------------------
step("4. Corner report on a 4:1 contraction, sharp and rounded")
sharp = aq.contraction(4, 2, 4, 0.5)
rounded = aq.contraction_rounded(4, 2, 4, 0.5, radius=0.1)
aq.corner_report(sharp, law)
aq.corner_report(rounded, law)

# 5. Geometry gallery: build every shape and list its singular corners ---------------------
step("5. Geometry gallery")
shapes = {
    'bend (sharp)': aq.bend(2, 2, 1),
    'bend (rounded)': aq.bend(2, 2, 1, inner_radius=0.2, outer_radius=0.5),
    'forward step': aq.forward_step(2, 2, 3, 0.8),
    'stenosis': aq.stenosis(2, 1, 0.6, 0.4, 3),
    'smooth stenosis': aq.smooth_stenosis(6, 1, 0.5, 0.5),
    'hopper': aq.hopper(3, 0.6, 3, L_out=0.5),
    'Y-junction': aq.y_junction(2, 1, 3, angle_deg=60),
    'triangular cavity': aq.triangular_cavity(2, 2),
    'obstacle array': aq.obstacle_array(6, 2, 3, 2, 0.25, stagger=True),
}
for name, d in shapes.items():
    rows = aq.corner_report(d, law, verbose=False)
    print(f"  {name:18s} area {d.area():7.3f}   corners {len(rows):2d}   singular {sum(r['singular'] for r in rows)}")

# 6. Inverse problem (experimental) ----------------------------------------------------------
step("6. aq.inverse (experimental): fit the yield stress to velocity data")
xs, ys = np.meshgrid(np.linspace(0.8, 3.2, 4), np.linspace(-0.75, 0.75, 6), indexing='ij')
pts = np.c_[xs.ravel(), ys.ravel()]
data = np.c_[inflow(pts[:, 0], pts[:, 1]), 0*pts[:, 0]]       # here: the developed profile itself
start = aq.HerschelBulkleySolvent(1.0, 0.5, 0.1, 0.1)
inv = aq.inverse(dom, bcs, pts, data, start, fit=('tau_y',), side=0.2, delta=0.02,
                 iters=IT, polish_iters=IT//2, lbfgs=LB, verbose=False, **NET)
print(inv.summary())
print("\n(the certified misfit interval is still wide at this budget; see README, section on inverse problems)")
print(f"\nDone in {time.time() - t_start:.0f}s")
