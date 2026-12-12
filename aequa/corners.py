"""
Corner toolkit: every vertex of any geometry, its opening angle, the local Stokes exponents, and what
they mean for the certificate.

Near a vertex with fluid sector 0 < theta < omega the Stokes stream function behaves like
psi ~ r^(1+z) f(theta), with
    f = a cos(z th) cos(th) + b sin(z th) sin(th)/z + c cos(z th) sin(th) + d sin(z th) cos(th)/z
(a basis of the four biharmonic modes, regular at z = 0). Each wall gives two conditions:
    no-slip (any Dirichlet velocity, rescaled):  f = f' = 0
    slip / symmetry line / free surface:          f = f'' = 0
z solves det M(z) = 0 (complex z allowed: Moffatt eddies). Velocity ~ r^z, strain and stress ~ r^(z-1):
    Re z < 1   singular stress (re-entrant corners: z = 0.5445 at 270 degrees),
    complex z  an infinite sequence of corner eddies (opening below 146.3 degrees, no-slip both sides).
The certificate needs the gap density integrable at the vertex, which the solver's corner terms
guarantee only if the exponent exceeds the law's floor (certificate note, Lemmas 3.1, 3.2):
    1 + Re z > law.lam_min      (with inertia: law.lam_min_inertial).
For a shear-thinning law the true exponent differs from the Stokes one; the solver learns it,
starting from 1 + z, and keeps it above the floor.
"""
import math
import cmath
import numpy as np

KINDS = ('noslip', 'slip')


def _basis(z, th):
    """f, f', f'' of the four modes at angle th (complex z)"""
    c, s = cmath.cos(th), cmath.sin(th)
    cz, sz = cmath.cos(z*th), cmath.sin(z*th)
    sinc = sz/z if abs(z) > 1e-12 else th
    cosz_d = -z*sz                       # d/dth cos(z th)
    sinc_d = cz                          # d/dth sin(z th)/z
    f = [cz*c, sinc*s, cz*s, sinc*c]
    fp = [cosz_d*c - cz*s, sinc_d*s + sinc*c, cosz_d*s + cz*c, sinc_d*c - sinc*s]
    # second derivatives: (g h)'' = g'' h + 2 g' h' + g h''; cos'' = -cos, (cos z th)'' = -z^2 cos z th
    cz2, sinc2 = -z*z*cz, -z*sz          # second derivatives of cos(z th), sin(z th)/z
    fpp = [cz2*c - 2*cosz_d*s - cz*c, sinc2*s + 2*sinc_d*c - sinc*s,
           cz2*s + 2*cosz_d*c - cz*s, sinc2*c - 2*sinc_d*s - sinc*c]
    return f, fp, fpp


def _matrix(z, omega, kinds):
    rows = []
    for th, kind in ((0.0, kinds[0]), (omega, kinds[1])):
        f, fp, fpp = _basis(z, th)
        rows.append(f); rows.append(fp if kind == 'noslip' else fpp)
    return np.array(rows, dtype=complex)


def _det(z, omega, kinds):
    return np.linalg.det(_matrix(z, omega, kinds))


def wedge_exponents(omega, kinds=('noslip', 'noslip'), n=4, re_max=4.0, im_max=4.0):
    """the n smallest finite-energy roots z (Re z > 0, Im z >= 0) of the Stokes corner problem for a wedge of opening
    omega (radians) with wall types kinds = (wall at theta = 0, wall at theta = omega).
    Velocity ~ r^z, stress ~ r^(z - 1). Spurious roots of the basis (z = 1, where two modes coincide)
    are removed unless they are genuine (checked by the rank of M)."""
    for k in kinds:
        if k not in KINDS: raise ValueError(f"wall kind must be one of {KINDS}")
    roots = []
    for re in np.linspace(0.02, re_max, 45):
        for im in np.linspace(0.0, im_max, 21):
            z = complex(re, im)
            ok = True
            for _ in range(80):
                D = _det(z, omega, kinds)
                h = 1e-7*(1 + abs(z))
                dD = (_det(z + h, omega, kinds) - _det(z - h, omega, kinds))/(2*h)
                if dD == 0 or not np.isfinite(dD): ok = False; break
                step = D/dD
                if abs(step) > 0.25: step *= 0.25/abs(step)          # damped Newton
                z = z - step
                if not (-1 < z.real < 2*re_max and abs(z.imag) < 2*im_max): ok = False; break
                if abs(step) < 1e-13*(1 + abs(z)): break
            if not ok: continue
            if not (1e-6 < z.real < re_max + 1e-9 and z.imag > -1e-8): continue      # finite energy: Re z > 0
            if abs(_det(z, omega, kinds)) > 1e-9*max(1.0, abs(z))**4: continue
            z = complex(z.real, abs(z.imag) if abs(z.imag) > 1e-8 else 0.0)
            if abs(z - 1) < 1e-6:
                # basis degenerate at z = 1: genuine only if the true modes (cos2t, sin2t, 1, t) admit it
                if not _genuine_z1(omega, kinds): continue
            if all(abs(z - r) > 1e-6 for r in roots): roots.append(z)
    roots.sort(key=lambda r: (round(r.real, 9), r.imag))
    return roots[:n]


def _genuine_z1(omega, kinds):
    """z = 1 (psi ~ r^2): modes cos 2t, sin 2t, 1, t"""
    def rows(th, kind):
        f = [math.cos(2*th), math.sin(2*th), 1.0, th]
        fp = [-2*math.sin(2*th), 2*math.cos(2*th), 0.0, 1.0]
        fpp = [-4*math.cos(2*th), -4*math.sin(2*th), 0.0, 0.0]
        return [f, fp if kind == 'noslip' else fpp]
    M = np.array(rows(0.0, kinds[0]) + rows(omega, kinds[1]))
    return np.linalg.matrix_rank(M, tol=1e-10) < 4


def moffatt_eddies(omega, kinds=('noslip', 'noslip')):
    """True if the leading root is complex: an infinite sequence of eddies in the corner"""
    r = wedge_exponents(omega, kinds, n=1)
    return bool(r) and r[0].imag > 1e-8


def _end_tangent(pc, end):
    lo, hi, _ = pc.prange()
    p = np.array([hi if end == 'end' else lo])
    t = np.asarray(pc.dxdp(p), float).reshape(-1, 2)[0]
    return t/np.linalg.norm(t), np.asarray(pc.point(p), float).reshape(-1, 2)[0]


def vertices(dom, tol=1e-7):
    """every vertex of every loop (straight-straight, straight-curve, curve-curve): position,
    fluid opening angle omega, and the boundary tags on both sides"""
    out = []
    for L in [dom.outer_loop] + dom.hole_loops:
        n = len(L)
        if n == 1 and L[0].prange()[2]: continue            # smooth closed curve: no vertex
        for k in range(n):
            A, B = L[k], L[(k + 1) % n]
            tA, V = _end_tangent(A, 'end'); tB, _ = _end_tangent(B, 'start')
            turn = math.atan2(tA[0]*tB[1] - tA[1]*tB[0], float(tA @ tB))
            ang = math.pi - turn if A.side > 0 else math.pi + turn
            if abs(ang - math.pi) < tol: continue            # tangent continuation: no vertex
            out.append(dict(V=V, omega=ang, tags=(A.tag, B.tag)))
    return out


def corner_report(dom, law=None, rho=0.0, kinds=None, verbose=True):
    """table of all vertices of `dom`: opening angle, leading Stokes exponent z (velocity ~ r^z,
    stress ~ r^(z-1)), eddies, and whether the exponent clears the law's integrability floor.
    kinds: optional dict tag -> 'noslip' | 'slip' (default: every boundary is a Dirichlet wall)."""
    kinds = kinds or {}
    rows = []
    for v in vertices(dom):
        kk = (kinds.get(v['tags'][1], 'noslip'), kinds.get(v['tags'][0], 'noslip'))
        r = wedge_exponents(v['omega'], kk, n=1)
        z = r[0] if r else None
        row = dict(V=v['V'], deg=math.degrees(v['omega']), tags=v['tags'], kinds=kk, z=z,
                   singular=(z is not None and z.real < 1 - 1e-9),
                   eddies=(z is not None and z.imag > 1e-8))
        if law is not None and z is not None:
            floor = law.lam_min_inertial if rho > 0 else law.lam_min
            row['floor'] = floor
            row['clears_floor'] = 1 + z.real > floor
        rows.append(row)
    if verbose:
        print(f"{'vertex':>22} {'angle':>8} {'z (vel ~ r^z)':>18} {'stress':>12}  notes")
        for r in rows:
            z = r['z']
            zs = '-' if z is None else (f"{z.real:.4f}" + (f"{z.imag:+.4f}i" if r['eddies'] else ''))
            st = '-' if z is None else ('r^' + f"{z.real - 1:.3f}" if r['singular'] else 'bounded')
            notes = []
            if r['singular']: notes.append('singular stress: corner enrichment active')
            if r['eddies']: notes.append('Moffatt eddies')
            if 'clears_floor' in r and not r['clears_floor']:
                notes.append(f"BELOW the law's floor {r['floor']:.3f}: certificate needs grading/rounding")
            print(f"({r['V'][0]:9.4g}, {r['V'][1]:9.4g}) {r['deg']:8.2f} {zs:>18} {st:>12}  " + "; ".join(notes))
    return rows


def round_corner(vertices_xy, k, radius, n_arc=None):
    """replace vertex k of a polygon (list of (x, y), counter-clockwise) by a circular fillet of the
    given radius, tangent to both edges; returns the new vertex list with the arc as a polyline
    of n_arc points (default: 2 per degree of turn). Rounding removes the stress singularity
    (the exponent becomes 2 at a smooth boundary), at the price of a radius-sized feature to resolve."""
    V = [np.asarray(p, float) for p in vertices_xy]
    P, A, B = V[k], V[k - 1], V[(k + 1) % len(V)]
    u = (A - P)/np.linalg.norm(A - P); w = (B - P)/np.linalg.norm(B - P)
    half = 0.5*math.acos(np.clip(u @ w, -1, 1))
    d = radius/math.tan(half)
    if d >= min(np.linalg.norm(A - P), np.linalg.norm(B - P)):
        raise ValueError("fillet radius too large for the adjacent edges")
    T1, T2 = P + d*u, P + d*w
    bis = (u + w)/np.linalg.norm(u + w)
    C = P + bis*radius/math.sin(half)
    a1, a2 = math.atan2(*(T1 - C)[::-1]), math.atan2(*(T2 - C)[::-1])
    da = (a2 - a1 + math.pi) % (2*math.pi) - math.pi
    m = n_arc or max(4, int(2*abs(math.degrees(da))))
    arc = [C + radius*np.array([math.cos(a1 + da*t), math.sin(a1 + da*t)]) for t in np.linspace(0, 1, m)]
    return [tuple(p) for p in V[:k]] + [tuple(p) for p in arc] + [tuple(p) for p in V[k + 1:]]
