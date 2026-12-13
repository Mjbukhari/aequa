"""aq.check on external fields with a known error.
Exact field: Poiseuille u* = (1.5 (1 - y^2), 0) in the channel (0, 3) x (-1, 1), Newtonian mu = 1, Stokes.
External fields: u* + delta * (perturbation), with the true error ||eps(u* - d)|| computed on a fine grid.
The certified bound B_d must contain it."""
import math
import numpy as np
import aequa as aq

L = 3.0


def exact(x, y): return 1.5*(1 - y**2), 0*x


def bump_divfree(x, y):
    # curl of b = (1 - y^2)^2 sin(pi x/L)^2 x-shape: zero velocity on the walls
    s, c = np.sin(np.pi*x/L), np.cos(np.pi*x/L)
    b_y = -4*y*(1 - y**2)*s**2
    b_x = (1 - y**2)**2*2*s*c*np.pi/L
    return b_y, -b_x


def bump_notdivfree(x, y):
    return np.sin(np.pi*x/L)*np.cos(np.pi*y/2), np.zeros_like(x)


def true_err(delta, pert):
    # ||eps(d - u*)|| = delta ||eps(pert)|| on a fine grid (central differences)
    n = 600; xs = (np.arange(n) + 0.5)*L/n; ys = -1 + (np.arange(n) + 0.5)*2/n
    X, Y = np.meshgrid(xs, ys, indexing='ij'); h = 1e-6
    u = lambda x, y: np.array(pert(x, y))
    ux = (u(X + h, Y) - u(X - h, Y))/(2*h); uy = (u(X, Y + h) - u(X, Y - h))/(2*h)
    e11, e22, e12 = ux[0], uy[1], 0.5*(uy[0] + ux[1])
    return delta*math.sqrt(((e11**2 + e22**2 + 2*e12**2)*(L/n)*(2/n)).sum())


def _run(pert, delta):
    field = lambda x, y: tuple(np.asarray(a) + delta*np.asarray(b) for a, b in zip(exact(x, y), pert(x, y)))
    dom = aq.channel(L, 2.0)
    prof = aq.poiseuille_profile(-1.0, 1.0, 1.0)
    out = aq.check(dom, aq.Newtonian(1.0), {'inlet': aq.Profile(prof, (1, 0)), 'outlet': aq.Profile(prof, (1, 0)),
                                            'wall': aq.NoSlip()},
                   field, fit_iters=600, dual_iters=600, lbfgs=60, width=24, depth=3, verbose=False)
    te = true_err(delta, pert)
    print(f"true ||eps(u* - d)|| = {te:.4e}   certified B_d = {out.info['B_d']:.4e}   "
          f"effectivity {out.info['B_d']/te:.2f}   (D = {out.D:.3e}, B_v = {out.info['B_v']:.3e})")
    return out, te


def test_check_divfree_perturbation():
    out, te = _run(bump_divfree, 0.05)
    assert out.info['B_d'] >= te


def test_check_non_divfree_perturbation():
    out, te = _run(bump_notdivfree, 0.05)
    assert out.info['B_d'] >= te
