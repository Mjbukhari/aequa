"""AEQUA: gap-certified neural solver for generalised-Newtonian flow (prototype)."""
from .geometry import (Domain, Segment, Circle, Curve, NoSlip, MovingWall, Rotating, Profile, Velocity,
                       polygon_loop, circle, square, rectangle, triangle, regular_polygon, ellipse,
                       closed_curve, graph, channel, contraction, expansion, backward_step, t_junction,
                       cross_slot, cavity, wavy_channel, annulus, poiseuille_profile, powerlaw_profile,
                       reentrant_corners, rounded_polygon_loop, polygon_domain, contraction_rounded,
                       forward_step, stenosis, smooth_stenosis, bend, hopper, y_junction, triangular_cavity,
                       obstacle_array)
from .corners import wedge_exponents, corner_report, vertices, moffatt_eddies
from .rheology import (Newtonian, PowerLaw, HerschelBulkley, HerschelBulkleySolvent, Bingham, Carreau, CarreauYasuda, Casson, Cross,
                       Williamson, check_convex)
from .profiles import developed_profile, Developed
from .solver import Solver
from .theta import theta_bound
from .api import solve, Result
from .inertia import certify_inertia, continuation, oseen_infsup, residual_norm
from .check import check, CheckResult
from .inverse import data_alarm, inverse, inverse_scan, misfit   # inverse, inverse_scan: experimental
from .coupled import Heat, Thixotropy, FENEP, Arrhenius, ConstantViscosity

__version__ = "0.4.1"
