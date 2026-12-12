"""Checks of aequa.inertia (v0.4):
  1. Oseen inf-sup estimate: with inertia off, sigma = 2 mu exactly for the Newtonian law
     (the viscous form is 2 mu times the Gram matrix of the basis), on a channel with an obstacle.
  2. Newtonian residual identity: r^2 = 4 mu gap pointwise, so ||r|| = 2 sqrt(mu G).
  3. Hybrid bound (Thm 9.1) holds against the exact Poiseuille solution with inertia.
"""
import math
import numpy as np
import torch
import aequa as aq
from aequa.inertia import oseen_infsup, residual_density, hybrid_bound, residual_norm

DT = torch.float64


def _randomise(S, scale=0.3, seed=1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in S.parameters():
            p.add_(scale*torch.randn(p.shape, generator=g, dtype=DT))


def test_sigma_stokes_is_2mu():
    mu = 0.7
    dom = aq.channel(4.0, 2.0, x0=-1.0, obstacles=[aq.circle((0.5, 0.0), 0.3, 'cyl')])
    prof = aq.poiseuille_profile(-1.0, 1.0, 1.0)
    dom.set_bc({'inlet': aq.Profile(prof, (1, 0)), 'outlet': aq.Profile(prof, (1, 0)),
                'wall': aq.NoSlip(), 'cyl': aq.NoSlip()})
    S = aq.Solver(dom, aq.Newtonian(mu), rho=0.0, width=16, depth=2)
    _randomise(S)
    s = oseen_infsup(S, K=6, with_inertia=False)['sigma']
    assert abs(s - 2*mu) < 1e-8*2*mu, s


def test_newtonian_residual_identity():
    mu = 0.3
    dom = aq.channel(3.0, 2.0)
    prof = aq.poiseuille_profile(-1.0, 1.0, 1.0)
    dom.set_bc({'inlet': aq.Profile(prof, (1, 0)), 'outlet': aq.Profile(prof, (1, 0)), 'wall': aq.NoSlip()})
    S = aq.Solver(dom, aq.Newtonian(mu), rho=1.0, width=16, depth=2)
    _randomise(S)
    P, W = S.quadrature()
    r2 = residual_density(S, P)
    gap = S.evaluate(P, keys=('gap',))['gap']
    assert np.max(np.abs(r2 - 4*mu*gap))/np.max(np.abs(r2)) < 1e-9


def test_hybrid_bound_poiseuille():
    mu, rho = 1.0, 2.0
    dom = aq.channel(3.0, 2.0)
    prof = aq.poiseuille_profile(-1.0, 1.0, 1.0)              # u = 1.5 (1 - y^2): exact with inertia
    res = aq.solve(dom, aq.Newtonian(mu), {'inlet': aq.Profile(prof, (1, 0)), 'outlet': aq.Profile(prof, (1, 0)),
                                           'wall': aq.NoSlip()},
                   rho=rho, iters=150, lbfgs=0, width=16, depth=2, verbose=False)
    h = res.inertia['hybrid']
    assert h['ok'], h
    S = res.solver
    P, W = S.quadrature()
    f = S.evaluate(P, keys=('e11', 'e12'))
    a_ex = 0*P[:, 0]; b_ex = 0.5*(-3.0*P[:, 1])               # eps12 = u_y/2 = -1.5 y
    err = math.sqrt((2*((f['e11'] - a_ex)**2 + (f['e12'] - b_ex)**2)*W).sum())
    assert err <= h['bound'], (err, h['bound'])
    print(f"theta {res.theta:.3f}  true {err:.3e}  bound {h['bound']:.3e}  effectivity {h['bound']/err:.2f}")
