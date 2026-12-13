"""Coupled models against exact (developed) solutions: certified bound vs true error.
1. heat, one-way: plane Couette with viscous heating, constant viscosity (T parabolic, closed form)
2. heat, two-way: plane Couette, Arrhenius viscosity (Nahme problem; reference by a 1D BVP solve to 1e-10)
3. thixotropy: Moore model, developed channel flow (equilibrium structure, exact 1D profile)
4. FENE-P: developed channel flow (viscometric relations, exact 1D profile)
Each lift carries a bump that the network must remove."""
import json, math, sys, time
import numpy as np, torch
from scipy.integrate import solve_bvp
import aequa as aq
from aequa.coupled import (Heat, Thixotropy, FENEP, Arrhenius, ConstantViscosity, ThixoEquilibrium,
                           FENEPViscometric, fenep_viscometric_f, torch_profile)

BUDGET = dict(rounds=int(sys.argv[2]) if len(sys.argv) > 2 else 3, flow_iters=int(sys.argv[1]) if len(sys.argv) > 1 else 1000,
              aux_iters=int(sys.argv[1]) if len(sys.argv) > 1 else 1000, lbfgs=60)
NET = dict(width=32, depth=3, aux_width=32, aux_depth=3)
which = sys.argv[3].split(',') if len(sys.argv) > 3 else ['heat1', 'heat2', 'thixo', 'fenep']
T = lambda a: torch.as_tensor(a, dtype=torch.float64)
out = {}

def true_err(model, rule, u_ex, dudy_ex, aux_ex):
    """||eps(u_ex - v)||_F and ||c_ex - c_h||_L2 on a rule (dudy_ex: shear rate of the exact profile)"""
    P, W = rule.P, rule.W
    f = model.S.evaluate(P, keys=('e11', 'e12', 'u', 'v'))
    a, b = f['e11'], f['e12'] - 0.5*dudy_ex(P[:, 1])
    ef = math.sqrt((W*2*(a*a + b*b)).sum())
    ch = aux_ex(model, P)
    return ef, math.sqrt((W*ch).sum())

def couette_domain(L, H):
    return aq.polygon_domain([(0, 0), (L, 0), (L, H), (0, H)], ['bottom', 'outlet', 'top', 'inlet'])

# ---------------------------------------------------------------- 1. heat one-way
if 'heat1' in which:
    t0 = time.time(); L, H, U, mu, k, T0 = 2.0, 1.0, 1.0, 1.0, 1.0, 1.0
    q = mu*(U/H)**2
    Tex = lambda y: T0 + q*y*(H - y)/(2*k)
    dom = couette_domain(L, H)
    prof = lambda x, y: U*y/H
    bcs = {'bottom': aq.NoSlip(), 'top': aq.MovingWall(U), 'inlet': aq.Profile(prof, (1, 0)), 'outlet': aq.Profile(prof, (1, 0))}
    lift = lambda x, y: Tex(y) + 0.3*torch.sin(math.pi*x/L)*4*y*(H - y)/H**2
    m = Heat(dom, aq.Newtonian(mu), bcs, lift, k, **NET).train(**BUDGET)
    r = m.certify()
    def aux_ex(model, P):
        Th = model.pointwise(P, ('T',))['T']; return (Th - Tex(P[:, 1]))**2
    R = m.S.rule(None, 24) if False else aq.coupled.TwoRules(m.S).fine
    ef, eT = true_err(m, R, None, lambda y: np.full_like(y, U/H), aux_ex)
    out['heat1'] = dict(bound_flow=r.info['A'], true_flow=ef, bound_T=r.info['E'], true_T=eT, time=time.time() - t0)
    print('heat1', out['heat1'], flush=True)

# ---------------------------------------------------------------- 2. heat two-way (Nahme)
if 'heat2' in which:
    t0 = time.time(); L, H, U, mu, k, T0 = 2.0, 1.0, 1.0, 1.0, 2.0, 0.0
    visc = Arrhenius(beta=1.0, T0=0.0, a_inf=0.7)
    # BVP: T'' = -tau^2/(k mu a(T)), T(0) = T(H) = T0, int_0^H tau/(mu a(T)) = U; unknown tau as parameter
    def rhs(y, Y, p):
        tau = p[0]; a = visc.ai + (1 - visc.ai)*np.exp(-visc.beta*(Y[0] - visc.T0))
        return np.vstack([Y[1], -tau**2/(k*mu*a), tau/(mu*a)])
    def bc(Ya, Yb, p): return np.array([Ya[0] - T0, Yb[0] - T0, Ya[2], Yb[2] - U])
    ys = np.linspace(0, H, 201)
    sol = solve_bvp(rhs, bc, ys, np.vstack([np.full_like(ys, T0), 0*ys, U*ys/H]), p=[mu*U/H], tol=1e-10, max_nodes=100000)
    assert sol.success, sol.message
    tau = sol.p[0]
    Tex = lambda y: sol.sol(np.asarray(y))[0]
    uex = lambda y: sol.sol(np.asarray(y))[2]
    dudy = lambda y: tau/(mu*(visc.ai + (1 - visc.ai)*np.exp(-visc.beta*(Tex(y) - visc.T0))))
    dom = couette_domain(L, H)
    prof = lambda x, y: uex(y)
    bcs = {'bottom': aq.NoSlip(), 'top': aq.MovingWall(U), 'inlet': aq.Profile(prof, (1, 0)), 'outlet': aq.Profile(prof, (1, 0))}
    Tt = torch_profile(Tex, 0.0, H)        # differentiable lift (Chebyshev; error printed)
    print('  T lift interpolation error', Tt.err)
    def lift(x, y):
        return Tt(y) + 0.1*torch.sin(math.pi*x/L)*4*y*(H - y)/H**2
    m = Heat(dom, aq.Newtonian(mu), bcs, lift, k, viscosity=visc, **NET).train(**BUDGET)
    r = m.certify()
    def aux_ex(model, P):
        Th = model.pointwise(P, ('T',))['T']; return (Th - Tex(P[:, 1]))**2
    R = aq.coupled.TwoRules(m.S).fine
    ef, eT = true_err(m, R, None, dudy, aux_ex)
    out['heat2'] = dict(bound_flow=r.info['A'], true_flow=ef, bound_T=r.info['E'], true_T=eT, tau=tau, time=time.time() - t0)
    print('heat2', out['heat2'], flush=True)

# ---------------------------------------------------------------- 3. thixotropy
if 'thixo' in which:
    t0 = time.time(); L = 3.0
    ei, es, ka, kb = 1.0, 0.3, 5.0, 2.5
    lawq = ThixoEquilibrium(ei, es, ka, kb)
    D = aq.Developed(lawq, -1.0, 1.0, 1.0)
    dom = aq.channel(L, 2.0)
    prof = lambda x, y: D.speed(y)
    bcs = {'inlet': aq.Profile(prof, (1, 0)), 'outlet': aq.Profile(prof, (1, 0)), 'wall': aq.NoSlip()}
    lam_ex = lambda y: ka/(ka + kb*np.abs(D.dudy(y)))
    lt = torch_profile(lam_ex, 0.0, 1.0, deg=64)     # lambda_eq has a kink at y = 0: fit in s = |y|
    print('  lambda lift interpolation error', lt.err)
    def lift(x, y):
        return lt(torch.abs(y)) + 0.2*(x/L)*(1 - y**2)
    m = Thixotropy(dom, bcs, ei, es, ka, kb, lift, **NET).train(**BUDGET)
    r = m.certify()
    def aux_ex(model, P):
        lh = model.pointwise(P, ('lam',))['lam']; return (lh - lam_ex(P[:, 1]))**2
    R = aq.coupled.TwoRules(m.S).fine
    ef, el = true_err(m, R, None, D.dudy, aux_ex)
    out['thixo'] = dict(bound_flow=r.info['A'], true_flow=ef, bound_aux=r.info['E'], true_aux=el, time=time.time() - t0)
    print('thixo', out['thixo'], flush=True)

# ---------------------------------------------------------------- 4. FENE-P
if 'fenep' in which:
    t0 = time.time(); L = 3.0
    es, ep, Wi, b = 1.0, 0.1, 0.1, 50.0
    lawv = FENEPViscometric(es, ep, Wi, b)
    D = aq.Developed(lawv, -1.0, 1.0, 1.0)
    dom = aq.channel(L, 2.0)
    prof = lambda x, y: D.speed(y)
    bcs = {'inlet': aq.Profile(prof, (1, 0)), 'outlet': aq.Profile(prof, (1, 0)), 'wall': aq.NoSlip()}
    def A_ex(y):
        g = D.dudy(np.asarray(y)); f = fenep_viscometric_f(T(np.abs(g)), Wi, b).numpy()
        return 1/f + 2*(Wi*g)**2/f**3, Wi*g/f**2, 1/f
    ft = [torch_profile(lambda yy, i=i: A_ex(yy)[i], -1.0, 1.0, deg=64) for i in range(3)]
    print('  A lift interpolation errors', [g.err for g in ft])
    def lift(x, y):
        bump = 0.1*(x/L)*(1 - y**2)
        return ft[0](y) + bump, ft[1](y), ft[2](y) + bump
    m = FENEP(dom, bcs, es, ep, Wi, b, lift, delta=0.3, **NET).train(**BUDGET)
    r = m.certify()
    def aux_ex(model, P):
        q = model.pointwise(P, ('A11', 'A12', 'A22'))
        e11, e12, e22 = A_ex(P[:, 1])
        return (q['A11'] - e11)**2 + 2*(q['A12'] - e12)**2 + (q['A22'] - e22)**2
    R = aq.coupled.TwoRules(m.S).fine
    ef, eA = true_err(m, R, None, D.dudy, aux_ex)
    out['fenep'] = dict(bound_flow=r.info['A'], true_flow=ef, bound_aux=r.info['E'], true_aux=eA, time=time.time() - t0)
    print('fenep', out['fenep'], flush=True)

json.dump(out, open(f"benchmarks/results/b5_coupled_exact_{BUDGET['flow_iters']}_{BUDGET['rounds']}.json", 'w'), indent=1, default=float)
