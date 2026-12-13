"""Corner toolkit: Stokes exponents against classical values, and the vertex report on the shape library."""
import math
import aequa as aq
from aequa.corners import wedge_exponents


def test_classical_exponents():
    z = wedge_exponents(math.radians(270))[0]                       # re-entrant no-slip corner
    assert abs(z.real - 0.544484) < 1e-5 and z.imag == 0
    z = wedge_exponents(math.radians(90))[0]                        # Moffatt (1964), 90 degrees: 1 + z = 3.7396 + 1.1190 i
    assert abs(z.real - 2.7396) < 1e-4 and abs(z.imag - 1.1190) < 1e-4
    z = wedge_exponents(math.pi)[0]                                 # flat wall: shear flow psi ~ r^2
    assert abs(z - 1) < 1e-8
    z = wedge_exponents(math.radians(90), ('slip', 'slip'))[0]      # stagnation-point flow
    assert abs(z - 1) < 1e-8
    z = wedge_exponents(math.radians(270), ('slip', 'slip'))[0]     # harmonic mode psi ~ r^(4/3)
    assert abs(z - 1/3) < 1e-8


def test_vertex_report_on_shapes():
    law = aq.HerschelBulkley(1, 0.5)
    cases = [(aq.contraction(4, 2, 4, 0.5), 2), (aq.contraction_rounded(4, 2, 4, 0.5, 0.15), 0),
             (aq.stenosis(2, 1, 0.6, 0.4, 3), 4), (aq.stenosis(2, 1, 0.6, 0.4, 3, round_radius=0.1), 0),
             (aq.bend(2, 2, 1), 1), (aq.bend(2, 2, 1, inner_radius=0.2, outer_radius=0.5), 0),
             (aq.y_junction(2, 1, 3, 60), 3), (aq.hopper(3, 0.6, 3, L_out=0.5), 2), (aq.forward_step(2, 2, 3, 0.8), 1),
             (aq.smooth_stenosis(6, 1, 0.5, 0.5), 0)]
    for dom, n_sing in cases:
        rows = aq.corner_report(dom, law, verbose=False)
        assert sum(r['singular'] for r in rows) == n_sing
        assert all(r.get('clears_floor', True) for r in rows)
    # filleted areas: contraction 20 + 2 r^2 (1 - pi/4)
    assert abs(aq.contraction_rounded(4, 2, 4, 0.5, 0.15).area() - (20 + 2*0.15**2*(1 - math.pi/4))) < 1e-3
