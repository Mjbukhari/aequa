# Aequa: certified physics-informed neural networks (PINNs) for non-Newtonian flow

**Aequa** is a physics-informed neural network (PINN) solver for steady, incompressible, generalised-Newtonian flow in 2D that reports a **guaranteed, computable bound on its own error**.

A standard PINN gives you a velocity field and a loss value, but the loss value does not tell you how far the network is from the true solution. Aequa changes two things:

1. **Exact physics layers.** The network outputs pass through fixed differential layers, so incompressibility, the boundary conditions and the momentum balance hold *exactly*, for every value of the weights. Nothing is penalised, so there are no penalty weights to tune.
2. **The loss is the error.** Training minimises the primal-dual (duality) gap $G$. For Stokes flow, $G$ is *equal* to the energy error, so the number the network is trained on is the certified error, printed at the end.

Version 0.4.1. License AGPL-3.0. Author: M. Javed Bukhari.

---

## Contents

1. [Why another PINN?](#1-why-another-pinn)
2. [Comparison with other PINN methods](#2-comparison-with-other-pinn-methods)
3. [How it works](#3-how-it-works)
4. [Installation](#4-installation)
5. [Quick start (one call)](#5-quick-start-one-call)
6. [Examples you can run](#6-examples-you-can-run)
   * [6A. New in 0.4: easy tools with guarantees](#6a-new-in-04-easy-tools-with-guarantees)
7. [Fluids (rheology)](#7-fluids-rheology)
8. [Geometries](#8-geometries)
9. [Boundary conditions](#9-boundary-conditions)
10. [Reading the output: what is certified](#10-reading-the-output-what-is-certified)
11. [Solver options](#11-solver-options)
12. [Benchmarks](#12-benchmarks)
13. [Tests](#13-tests)
14. [Roadmap](#14-roadmap)
15. [Citing Aequa](#15-citing-aequa)
16. [License](#16-license)

---

## 1. Why another PINN?

PINNs (Raissi, Perdikaris and Karniadakis, 2019) are flexible and mesh-free, but they are known for three practical problems:

* **No error estimate.** A small residual loss does not guarantee a small error. You usually need a separate reference solution (often FEM) to know whether the PINN is right.
* **Loss balancing.** Residual, boundary and incompressibility terms are added with weights that have to be tuned, and training can fail when they are badly balanced.
* **Non-smooth laws.** Yield-stress fluids (Bingham, Herschel-Bulkley) are usually regularised (for example by Papanastasiou), which changes the physics and blurs plug zones.

Aequa addresses all three for generalised-Newtonian flow: the error bound comes out of the solve itself, there are no loss weights, and yield-stress laws are treated exactly through their convex conjugate, without regularisation.

---

## 2. Comparison with other PINN methods

The table summarises what each family of methods provides in the settings reported in the cited works.

* **Guaranteed bound:** the output carries a computable upper bound on the true error.
* **Loss is the bound:** training minimises that bound directly.
* **Two-sided:** the method also bounds the error, or the exact energy, from below.
* **Equals the error:** the certified value *is* the error, not just an upper estimate of it.
* **No unknown constants:** no domain-dependent stability, Friedrichs or Korn constant enters.
* **Constraints exact:** boundary conditions, incompressibility and (where a stress is learned) equilibrium hold exactly.
* **Exact yield law:** yield-stress fluids treated without regularisation.

| Approach | Guaranteed bound | Loss is the bound | Two-sided | Equals the error | No unknown constants | Constraints exact | Exact yield law |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Residual PINN (Raissi et al. 2019; PirateNets, Wang et al. 2024) | no | no | no | no | – | no | no |
| Hard-constrained PINN (Lu et al. 2021; Sukumar and Srivastava 2022; Richter-Powell et al. 2022) | no | no | no | no | – | partly | no |
| Deep Ritz (E and Yu 2018; Müller and Zeinhofer 2023) | no | no | no | no | – | partly | no |
| Post hoc PINN certification (Hillebrecht and Unger 2022, 2025; Eiras et al. 2024; Ernst, Rekatsinas and Urban 2025) | partly | no | no | no | no | – | – |
| Certified wavelet PINN (Ernst and Urban 2025) | yes | yes | no | no | no | – | – |
| Error-majorant training, incl. Astral (Muzalevsky and Repin 2021; Fanaskov et al. 2026) | yes | yes | no | no | no | partly | – |
| Primal-dual / CRE networks, linear problems (Guo and Haghighat 2022; Gaynutdinova et al. 2026) | yes | partly | partly | partly | partly | partly | – |
| Classical FEM (Taylor-Hood) | only with a separate a posteriori estimator | – | – | – | – | – | needs regularisation or augmented Lagrangian |
| **Aequa (this library)** | **yes** | **yes** | **yes** | **yes** | **yes** | **yes** | **yes** |

"Partly" means some of the properties hold, or some constraints are built in while others are penalised; "–" means not applicable or not reported.

**In short:** residual PINNs and Deep Ritz give no bound. Post hoc certification adds a bound after training, but it involves stability constants and is not what the network was trained on. Majorant methods (such as Astral) train on an upper bound, but it is one-sided and not sharp. Primal-dual networks come closest, but have been developed for linear problems. Aequa extends the primal-dual idea to **nonlinear, non-Newtonian and yield-stress flow**, with all constraints exact, so the certified quantity is the error itself.

---

## 3. How it works

Aequa trains two neural potentials and turns them into a velocity–stress pair $(v, m)$ by parameter-free differential layers:

* **Velocity:** $v = \mathrm{curl}\,\psi$, with $\psi = \psi_D + \phi^2 N_\theta$. Here $\psi_D$ is a transfinite lift of the boundary data and $\phi$ a distance function, so $\mathrm{div}\, v = 0$ and $v = v_D$ on the boundary *exactly*.
* **Stress:** $m$ is built from an Airy stress potential plus a particular solution, so $\mathrm{div}\, m + f = 0$ holds *exactly*.

Every law is written through a convex potential $F$ of the shear rate $\dot\gamma$. The loss is the primal-dual gap

$$
G(v, m) = \int_\Omega F\big(\dot\gamma(v)\big) + F^*\!\left(\tfrac{|m|}{\sqrt{2}}\right) - m : \varepsilon(v)\,\mathrm{d}x \;\ge\; 0 ,
$$

which is non-negative pointwise by the Fenchel–Young inequality. For Stokes flow ($\rho = 0$),

$$
G = E + E^* ,
$$

the sum of the primal and dual energy errors. So minimising $G$ is minimising the error, and the final value of $G$ is a certified error. From it Aequa also derives:

* an **energy enclosure** $J(v) - G \le J^* \le J(v)$ for the minimal dissipation,
* **norm bounds**, e.g. $\nu_* \int_\Omega |\varepsilon(u - v)|^2 \le G$ for laws with a viscosity floor $\nu_* > 0$,
* certified **power** and **pressure drop** for Stokes flow.

With inertia ($\rho > 0$), Aequa computes a constant $\theta$ and, when $\theta < 1$, certifies $E + E^* \le G/(1 - \theta)$.

The full mapping from printed numbers to theorems, with proofs, is in `docs/certificate_note.pdf`.

---

## 4. Installation

Requirements: Python 3.9 or newer, CPU is enough (no GPU needed).

```bash
git clone https://github.com/Mjbukhari/aequa.git
cd aequa
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .
pip install matplotlib             # used by the geometry module
```

Dependencies installed automatically: `numpy`, `scipy>=1.12`, `torch>=2.0`, `shapely>=2.1`.

Check the install:

```bash
python -c "import aequa as aq; print(aq.__version__)"
python examples/gallery.py         # builds every ready-made geometry, no training, a few seconds
```

---

## 5. Quick start (one call)

Carreau fluid flowing past a rotating cylinder in a channel:

```python
import aequa as aq

law  = aq.Carreau(eta0=1.0, eta_inf=0.05, lam=2.0, n=0.5)
dom  = aq.channel(8.0, 2.0, x0=-3.0,
                  obstacles=[aq.circle((0, 0), 0.3, 'cylinder')])
flow = aq.developed_profile(law, -1, 1, mean_speed=1.0)   # exact developed Carreau profile

res = aq.solve(dom, law,
               {'inlet':    aq.Profile(flow, (1, 0)),
                'outlet':   aq.Profile(flow, (1, 0)),
                'wall':     aq.NoSlip(),
                'cylinder': aq.Rotating((0, 0), omega=3.0)},
               rho=0.0)

print(res.summary())          # certified numbers, each labelled [exact] / [quadrature] / [sampled]
print("certified gap G =", res.G)

out = res([0.0, 1.0], [0.5, 0.5])   # velocity and pressure at any points
print(out['u'], out['v'], out['p'])
```

`aq.solve` trains the network, evaluates the gap with a deterministic quadrature, and prints which theorem applies to the result.

---

## 6. Examples you can run

Each example below is a complete script. For a fast pipeline check, add `iters=300, lbfgs=20, width=16, depth=2` to `aq.solve` (the numbers are then not converged, but the certificate is still valid for what was trained: it will simply be larger). Remove them for the real run.

### 6.1 Newtonian Poiseuille flow (sanity check with a known answer)

```python
import aequa as aq

law = aq.Newtonian(mu=1.0)
dom = aq.channel(4.0, 2.0, x0=0.0)
prof = aq.poiseuille_profile(-1.0, 1.0, mean_speed=1.0)

res = aq.solve(dom, law, {'inlet': aq.Profile(prof, (1, 0)),
                          'outlet': aq.Profile(prof, (1, 0)),
                          'wall': aq.NoSlip()})
print(res.summary())
```

The exact solution is the parabola itself, so the printed gap should be close to zero and the energy enclosure should contain the exact dissipation.

### 6.2 Herschel-Bulkley fluid through a 4:1 contraction (yield stress, no regularisation)

```python
import aequa as aq

law  = aq.HerschelBulkley(K=1.0, n=0.41, tau_y=0.5)
dom  = aq.contraction(12.0, 4.0, 8.0, 1.0)          # upstream half-width 4, downstream 1
up   = aq.developed_profile(law, -4.0, 4.0, mean_speed=0.25)
down = aq.developed_profile(law, -1.0, 1.0, mean_speed=1.0)   # same flux in and out

res = aq.solve(dom, law, {'inlet': aq.Profile(up, (1, 0)),
                          'outlet': aq.Profile(down, (1, 0)),
                          'wall': aq.NoSlip()})
print(res.summary())
```

The developed profiles include the exact plug zones. The two re-entrant corners get graded quadrature and corner singular functions automatically. A full study with experimental data (Carbopol, five flow rates, inertia, pressure taps) is in `examples/contraction_hb.py`.

### 6.3 Lid-driven cavity, shear-thinning power-law fluid

```python
import aequa as aq

law = aq.PowerLaw(K=1.0, n=0.5)
dom = aq.cavity(1.0, 1.0)
res = aq.solve(dom, law, {'lid': aq.MovingWall(1.0), 'wall': aq.NoSlip()})
print(res.summary())
```

The sharp lid has a velocity jump at the two top corners. Aequa checks this: it is accepted here because the growth exponent is $p = n + 1 = 1.5 < 2$ (finite dissipation), and rejected with an explanation for Newtonian or shear-thickening fluids.

### 6.4 Bingham fluid in an eccentric annulus (rotating inner cylinder)

```python
import aequa as aq

law = aq.Bingham(mu_p=1.0, tau_y=0.3)
dom = aq.annulus(1.0, 0.4, inner_center=(0.2, 0.0))
res = aq.solve(dom, law, {'outer': aq.NoSlip(),
                          'inner': aq.Rotating((0.2, 0.0), omega=1.0)})
print(res.summary())
```

### 6.5 Inertia: Stokes solve, then continuation

```python
import aequa as aq

law  = aq.Carreau(eta0=1.0, eta_inf=0.05, lam=2.0, n=0.5)
dom  = aq.channel(8.0, 2.0, x0=-3.0, obstacles=[aq.circle((0, 0), 0.3, 'cylinder')])
flow = aq.developed_profile(law, -1, 1, mean_speed=1.0)
bcs  = {'inlet': aq.Profile(flow, (1, 0)), 'outlet': aq.Profile(flow, (1, 0)),
        'wall': aq.NoSlip(), 'cylinder': aq.Rotating((0, 0), omega=3.0)}

stokes = aq.solve(dom, law, bcs, rho=0.0)                     # G = E + E* exactly
res    = aq.solve(dom, law, bcs, rho=1.0, warm_start=stokes)  # theta computed, bound if theta < 1
print("theta =", res.theta)
```

### 6.6 Your own geometry

```python
import numpy as np
import aequa as aq

# channel with an inclined ellipse and a square
dom = aq.channel(6.0, 2.0, x0=-2.0, obstacles=[
    aq.ellipse((0.0, 0.0), 0.4, 0.15, 'ellipse', angle=0.4),
    aq.square((2.0, 0.0), 0.4, 'square')])

# polygon from vertices (counter-clockwise), one tag per edge
dom2 = aq.Domain([(0, 0), (4, 0), (4, 1), (2, 1.5), (0, 1)],
                 ['wall', 'outlet', 'wall', 'wall', 'inlet'])

# peristaltic / corrugated channel with curved walls
dom3 = aq.wavy_channel(8.0, lambda x: 1 + 0.3*np.sin(np.pi*x/2),
                            lambda x: -1 - 0.3*np.sin(np.pi*x/2))
```

Every boundary piece carries a tag; `aq.solve` asks for exactly one boundary condition per tag and stops with a clear message if one is missing or if inflow and outflow do not balance.

### Scripts in `examples/`

| Script | What it shows |
|---|---|
| `gallery.py` | every ready-made geometry, its area, obstacles and re-entrant corners |
| `rotating_cylinder.py` | Carreau flow past a rotating cylinder, Stokes then inertia |
| `t_mixer_rotating_cylinder.py` | T-junction mixer with a rotor |
| `contraction_hb.py` | Herschel-Bulkley Carbopol through a 4:1 contraction, five flow rates (`QUICK=1` for a short run) |

---

## 6A. New in 0.4: easy tools with guarantees

Each tool is one call. Run them all at once with `python examples/quick_tour.py` (add `AEQUA_FAST=1` for a few-minute CPU run), or open `examples/kaggle_quick_tour.ipynb` on Kaggle with a GPU.

### Inertia: certificates beyond the Stokes regime

```python
res = aq.solve(dom, aq.Newtonian(1.0), bcs, rho=2.0)
print(res.summary())     # theta, and whichever bound applies
```

With $\rho > 0$ the summary now reports, besides the gap bound for $\theta < 1$:

* the **hybrid bound** for $\theta < 2$: $\|\varepsilon(u - v)\| \le \|r\| / (\nu_*(2 - \theta))$, with $r = |m - S(\varepsilon(v))|$ the constitutive residual;
* an **Oseen inf-sup estimate** $\sigma$ and the **Kantorovich test** $4\rho\, c_b \|r\| < \sigma^2$ for any $\theta$ (Newtonian). $\sigma$ is estimated by a Galerkin eigenvalue, not yet bounded rigorously, and the summary says so.

### `aq.check`: certify a velocity field from anywhere

You have a velocity field from CFD, PIV, another PINN or a paper. `aq.check` gives a guaranteed bound on its distance to the true solution:

```python
def my_field(x, y):                 # numpy in, numpy out; e.g. interpolated from a CFD export
    return u(x, y), v(x, y)

out = aq.check(dom, law, bcs, my_field)
print(out.summary())                # ||eps(u_true - field)|| <= B_d
heat = out.error_map(X, Y)          # where the field (or its stress) is wrong
```

How it works: an exactly admissible network $v$ is fitted to your field, its stress partner is trained on the gap, and
$\|\varepsilon(u - d)\| \le B_v + D$ with $B_v$ the certified error of $v$ and $D = \|\varepsilon(v - d)\|$ computed by quadrature. Your field does not need to be divergence free or to satisfy the boundary conditions exactly; whatever it gets wrong shows up in the bound.

### Corners: what every vertex means, on any geometry

```python
aq.corner_report(dom, law)
```

prints every vertex (straight-straight, straight-curve, curve-curve), its opening angle, the Stokes exponent $z$ (velocity $\sim r^{z}$, stress $\sim r^{z-1}$), whether the stress is singular, whether there are Moffatt eddies, and whether the corner clears the law's integrability floor. Lower level: `aq.wedge_exponents(omega, ('noslip', 'slip'))` for any opening and wall type (no-slip, or slip / symmetry line / free surface).

To remove a singular corner, round it: every polygon builder accepts `round_radius`, and `aq.rounded_polygon_loop(vertices, tags, radius, which)` fillets any vertex set (`'reentrant'`, `'all'`, a list, or `{vertex: radius}`).

### `aq.data_alarm`: prove that data and a model disagree (Newtonian)

You have velocity measurements (PIV, a CFD export, a colleague's simulation) as averages over small windows, and a model: geometry, boundary data, viscosity. `aq.data_alarm` gives a **guaranteed lower bound** on how badly the *true* solution of the model misfits the data:

```python
alarm = aq.data_alarm(dom, aq.Newtonian(mu), bcs, window_centres, measured_velocities, side=0.2, delta=noise_level)
print(alarm.summary())    # "ALARM: data and model are proven inconsistent"  or  "no alarm"
```

How it works:
* Let $M(w) = \big(\sum_i A_i\,\lvert\bar w_i - d_i\rvert^2\big)^{1/2}$ be the misfit, and let $s_i = (\bar v_i - d_i)/M(v)$.
* Cauchy–Schwarz gives $M(u) \ge L(u) = \sum_i A_i(\bar u_i - d_i)\cdot s_i$.
* An adjoint Stokes pair $(z_h, n_h)$, with gap $G_z$, is driven by the window source. Its particular stress is built in closed form from the logarithmic potential of each window.
* Together these give the second-order bound
$$M(u) \;\ge\; M(v) + (m - 2\mu\varepsilon(v),\, \varepsilon(z_h)) - 2\sqrt{G_v\,G_z}.$$

If this exceeds the noise level, the data (or the model) are proven wrong. On Poiseuille flow (`benchmarks/b6_data_alarm.py`), clean data give no alarm. A 5% corruption in a few windows, and a model with a 5% wrong inflow, are both proven inconsistent; the certified lower bounds reach 93% and 95% of the true misfit.

`aq.inverse` and `aq.inverse_scan` (fitting non-Newtonian parameters such as $\tau_y$, $n$) are **experimental**. They run, but their certified intervals are first order and still too wide to decide.

### More geometries

| call | shape |
|---|---|
| `aq.contraction_rounded(L_up, H_up, L_dn, H_dn, radius)` | 4:1 (or any) contraction with rounded lip corners |
| `aq.forward_step(L_up, H, L_dn, h_step)` | forward-facing step |
| `aq.stenosis(L_up, H, L_throat, h_throat, L_dn, round_radius=0)` | abrupt contraction-expansion |
| `aq.smooth_stenosis(length, H, depth, width)` | Gaussian constriction, no corners |
| `aq.bend(L_in, L_out, W, inner_radius=0, outer_radius=0)` | 90-degree bend |
| `aq.hopper(W_top, W_out, height, L_out=0)` | hopper, silo, wedge die |
| `aq.y_junction(L_in, W, L_arm, angle_deg)` | symmetric bifurcation |
| `aq.triangular_cavity(base, height)` | lid-driven triangular cavity |
| `aq.obstacle_array(length, height, nx, ny, radius, shape, stagger)` | arrays of cylinders, squares or triangles |
| `aq.polygon_domain(vertices, tags, round_radius=0)` | any polygon |

### New law: Herschel-Bulkley with a solvent viscosity

`aq.HerschelBulkleySolvent(K, n, tau_y, eta_inf)`: $\tau = \tau_y + K\dot\gamma^{n} + \eta_\infty\dot\gamma$. The solvent term gives a viscosity floor $\nu_* = \eta_\infty$, so yield-stress fluids such as Carbopol get the unconditional certificates (no strain tube).

### Coupled models: heat, thixotropy, FENE-P (new, `aequa.coupled`)

Each model trains the flow pair $(v, m)$ and a second network for the extra field (temperature $T_h$, structure $\lambda_h$, conformation $A_h$), alternating, and then certifies both together. The pattern is

$$2a_{\min}\nu_*\,\|\varepsilon(u-v)\| \le \|r_h\| + (\text{coupling})\,\|c - c_h\|,\qquad \|c - c_h\| \le (\text{residual bound}) + (\text{coupling})\,\|\varepsilon(u-v)\|,$$

with $r_h = m_s - a(c_h)S(\varepsilon(v))$ the computable constitutive residual. If the loop gain is $< 1$ the two inequalities give the bounds; otherwise the summary says no bound.

```python
# viscous heating, viscosity falling with temperature (Nahme problem)
m = aq.Heat(dom, aq.Newtonian(1.0), bcs, T_lift, k=2.0, viscosity=aq.Arrhenius(beta=1.0, T0=0.0, a_inf=0.7))
m.train(rounds=3); print(m.certify())

# Moore thixotropy: eta = eta_inf + eta_s * lambda,  u.grad(lambda) = k_a(1 - lambda) - k_b gd lambda
m = aq.Thixotropy(dom, bcs, eta_inf=1.0, eta_s=0.3, k_a=5.0, k_b=2.5, lambda_lift=lam_in)

# FENE-P (2D), certified inside a tube |A - A_h| <= delta
m = aq.FENEP(dom, bcs, eta_s=1.0, eta_p=0.1, Wi=0.1, b=50.0, A_lift=A_in, delta=0.3)
```

What each certificate needs and says:

| model | statement | assumptions |
|---|---|---|
| `Heat` | one-way ($a \equiv 1$): every solution within the bounds. Two-way: every solution is either within the bounds or at least $A_+$ away | law with a floor and a Lipschitz stress; Dirichlet temperature on the whole boundary; $T \ge \min T_D$ (maximum principle) |
| `Thixotropy` | every solution within the bounds | inflow boundary listed; $u\cdot n \ge 0$ elsewhere (checked on the data); $0 \le \lambda \le 1$ (maximum principle) |
| `FENEP` | **tube**: every solution with $\lvert A - A_h\rvert \le \delta$ pointwise is within the bounds | relaxation beats stretching: $(1 - \sqrt2 L_f\lvert A_h\rvert_\infty)/\mathrm{Wi} > 2\sup\lvert\nabla v\rvert$ |

Couplings in `Heat` go through integral norms only: Repin's majorant for the temperature, Ladyzhenskaya ($L^4$), and the Dirichlet Green function in $L^2$ and $L^4$ for the $L^1$ part of the heating source. `Thixotropy` and `FENEP` use suprema of the network fields [sampled], taken outside discs of radius $10^{-3}L$ around the vertices. Inside the discs, integrals and pointwise bounds are used instead. Exact-solution checks: `benchmarks/b5_coupled_exact.py`.

---

## 7. Fluids (rheology)

All laws are convex, written through a potential $F(\dot\gamma)$ with flow curve $\tau = F'(\dot\gamma)$.

| Law | Constructor | Flow curve / viscosity |
|---|---|---|
| Newtonian | `aq.Newtonian(mu)` | $\tau = \mu\dot\gamma$ |
| Power law | `aq.PowerLaw(K, n)` | $\tau = K\dot\gamma^n$ |
| Bingham | `aq.Bingham(mu_p, tau_y)` | $\tau = \tau_y + \mu_p\dot\gamma$ |
| Herschel-Bulkley | `aq.HerschelBulkley(K, n, tau_y)` | $\tau = \tau_y + K\dot\gamma^n$, $n \le 1$ or $1 < n \le 2$ |
| Carreau | `aq.Carreau(eta0, eta_inf, lam, n)` | $\eta = \eta_\infty + (\eta_0 - \eta_\infty)(1 + (\lambda\dot\gamma)^2)^{(n-1)/2}$ |
| Carreau-Yasuda | `aq.CarreauYasuda(eta0, eta_inf, lam, n, a)` | $\eta = \eta_\infty + (\eta_0 - \eta_\infty)(1 + (\lambda\dot\gamma)^a)^{(n-1)/a}$ |
| Casson | `aq.Casson(K, tau_y)` | $\sqrt{\tau} = \sqrt{\tau_y} + \sqrt{K\dot\gamma}$ |
| Cross | `aq.Cross(eta0, eta_inf, lam, m)` | $\eta = \eta_\infty + (\eta_0 - \eta_\infty)/(1 + (\lambda\dot\gamma)^m)$, $0 < m \le 1$ |
| Williamson | `aq.Williamson(eta0, eta_inf, lam)` | Cross with $m = 1$ |

Yield-stress laws are used **exactly**: no Papanastasiou or bi-viscosity regularisation enters the certificate. Where the conjugate $F^*$ has no closed form, Aequa evaluates a guaranteed upper bound of it, so the computed gap can only over-estimate the true gap. `aq.check_convex(law)` checks monotonicity and the Fenchel–Young identity numerically.

`aq.developed_profile(law, y0, y1, mean_speed)` returns the fully developed channel profile for any law above (accurate to about $10^{-15}$, plug zones included), ready to use as inlet and outlet data.

---

## 8. Geometries

**Building blocks.** Outer boundary and obstacles made of straight segments, circles, arcs, graphs $y = h(x)$ and any smooth closed curve.

**Ready-made domains** (boundary tags in brackets):

| Function | Domain | Tags |
|---|---|---|
| `aq.channel(length, height, x0, y0, obstacles)` | straight channel | inlet, outlet, wall |
| `aq.contraction(L_up, H_up, L_dn, H_dn)` | planar sudden contraction (e.g. 4:1) | inlet, outlet, wall |
| `aq.expansion(L_up, H_up, L_dn, H_dn)` | planar sudden expansion | inlet, outlet, wall |
| `aq.backward_step(L_up, h_in, L_dn, H)` | backward-facing step | inlet, outlet, wall |
| `aq.t_junction(L_in, W_in, L_branch, W_branch)` | T-junction | inlet, outlet1, outlet2, wall |
| `aq.cross_slot(L, W)` | cross-slot | inlet1, inlet2, outlet1, outlet2, wall |
| `aq.cavity(width, height)` | lid-driven cavity | lid, wall |
| `aq.wavy_channel(length, h_top, h_bot)` | peristaltic / corrugated channel | inlet, outlet, wall |
| `aq.annulus(R_out, R_in, center, inner_center)` | concentric or eccentric annulus | outer, inner |
| `aq.Domain(vertices, tags, holes)` | any polygon | your tags |

All tag names can be changed through keyword arguments (for example `aq.channel(..., wall='top_and_bottom')`).

**Obstacles** (any position, any tilt via `angle=`): `aq.circle`, `aq.square`, `aq.rectangle`, `aq.triangle`, `aq.regular_polygon`, `aq.ellipse`, `aq.closed_curve(fn)`. Any number of obstacles can be placed in any domain.

**Corners.** Re-entrant corners are found automatically (`aq.reentrant_corners(dom)`). They receive singular corner functions with learned exponents kept above the theoretical floors, and graded quadrature with an analytic tail bound, so the certificate stays valid at singular points.

---

## 9. Boundary conditions

| Constructor | Meaning |
|---|---|
| `aq.NoSlip()` | zero velocity |
| `aq.MovingWall(ux, uy=0)` | sliding wall (e.g. cavity lid) |
| `aq.Rotating(center, omega)` | rigid rotation, counter-clockwise for `omega > 0` |
| `aq.Profile(speed_fn, direction)` | speed `speed_fn(x, y)` along a unit direction (inlets, outlets) |
| `aq.Velocity(fn)` | any velocity `fn(x, y) -> (ux, uy)` |
| `aq.poiseuille_profile(y0, y1, mean_speed)` | Newtonian parabola |
| `aq.powerlaw_profile(y0, y1, mean_speed, n)` | developed power-law profile |
| `aq.developed_profile(law, y0, y1, mean_speed)` | developed profile for any law |

Boundary data are imposed exactly. Net flux must be zero (incompressibility); Aequa checks this and reports any tiny correction it applies.

---

## 10. Reading the output: what is certified

`res.summary()` prints the theorem that applies to the trained network and labels every number:

* **[exact]** holds for every weight value, by construction: $\mathrm{div}\, v = 0$, $v = v_D$, equilibrium of the stress, corner exponents above their floors.
* **[quadrature]** the gap $G$ by a deterministic rule with exact polygon and circle geometry, positive weights, geometric grading into corners and an analytic tail bound. The value used is fine + |fine − coarse| + tails. This is a converged quadrature, not an interval enclosure.
* **[sampled]** $\theta$ (inertial problems only), from network values on a grid with a Lipschitz safety margin.

What is printed in each regime:

| Regime | Statement printed |
|---|---|
| $\rho = 0$ (Stokes) | $G = E + E^*$ exactly; energy enclosure $J(v) - G \le J^* \le J(v)$; norm bounds; power and pressure-drop enclosures |
| $\rho > 0$, $\theta < 1$ | $E + E^* \le G/(1 - \theta)$ |
| $1 \le \theta < 2$ | existence and uniqueness near $v$; no numerical bound printed in 0.3 |
| $\theta \ge 2$ | not certified |

**Norm bounds.** $\nu_* \int|\varepsilon(u - v)|^2 \le$ bound whenever the law has a viscosity floor $\nu_* > 0$ (unconditional). Shear-thickening Herschel-Bulkley ($1 < n \le 2$) uses a weight $\propto \dot\gamma(v)^{n-1}$. Floorless shear-thinning laws use the sharp weight $F''\big(\sqrt{2}((1+\lambda)|\varepsilon(v)| + s)\big)$ in a tube statement, with $s = s_0 U/L$.

Useful attributes of the result: `res.G` (certified gap), `res.theta`, `res.gapinfo` (fine/coarse values, dissipation, tails), `res(x, y)` (fields at any points).

---

## 11. Solver options

```python
aq.solve(domain, law, bcs,
         rho=0.0,          # inertia (scaled density); 0 = Stokes
         iters=4000,       # Adam iterations
         lbfgs=300,        # L-BFGS iterations after Adam
         width=48, depth=4,
         batch=1536, lr=3e-3,
         warm_start=None,  # a previous Result, for continuation in rho or parameters
         theta=True,       # compute theta when rho > 0
         s0=0.1, lam=0.0,  # tube parameters for floorless shear-thinning laws
         seed=0, verbose=True)
```

Everything runs in float64.

---

## 12. Benchmarks

`benchmarks/BENCHMARKS.md` has the full results, figures and the scripts that produce them. On a 2-core CPU with small networks:

* **Exactness.** $G = E + E^*$ holds to $2 \times 10^{-10}$ for eight laws on random networks, and the certified power encloses the exact value.
* **Couette flow of a Carreau fluid (exact solution).** The certified energy-error bound is within a factor 1.1 (sharp tube weight) to 2.7 (unconditional floor) of the true error. The certified enclosures of the minimal dissipation and of the power contain the exact values. On the same problem, compared with **Deep Ritz, a hard-constrained PINN, a standard PINN and Taylor-Hood FEM**: FEM is the fastest in 2D and some baselines reach similar or smaller errors, but none of them prints a guaranteed bound.
* **Flow past a cylinder (no exact solution).** The certified enclosures of dissipation, power and pressure drop contain the converged FEM reference.

Results from the accompanying paper (Aequa: PINNs with error bounds for non-Newtonian flows): on a yield-stress contraction and on glacier flow, the ratio of certified to true error lay between 0.998 and 1.011 in every run with a reference. Against a penalised-equilibrium baseline at matched parameters and training time, Aequa's true energy error was 4.6 to 9 times smaller, and it kept plugs and stagnant zones that the other neural solvers lost or misplaced.

---

## 13. Tests

```bash
pip install -e .[test]
pytest
```

The suite checks the identity $G = E + E^*$ against exact solutions for 8 laws (defect $\le 2 \times 10^{-10}$), admissibility of the network output, the quadrature on 5 geometries and on singular corner densities, and boundary data on the full geometry gallery.

---

## 14. Roadmap

* rigorous (not estimated) Oseen inf-sup constant for the $\theta \ge 2$ check
* certified parameter recovery for non-Newtonian laws (value-function bound); `aq.data_alarm` for non-Newtonian laws
* interval-arithmetic verification of $G$ and $\theta$
* certified pressure drop with inertia (the Stokes case is already certified)
* outflow (traction) and periodic boundaries in the one-call API
* moving boundaries, 3D, GPU batching

### Changes in 0.4

* Inertial certificates beyond $\theta < 1$ (hybrid bound, Oseen inf-sup estimate, Kantorovich test)
* `aq.check` for external velocity fields; corner toolkit (`aq.corner_report`, `aq.wedge_exponents`, fillets)
* nine new geometries; `HerschelBulkleySolvent`
* coupled models with certificates: `aq.Heat` (viscous heating, Arrhenius viscosity), `aq.Thixotropy` (Moore), `aq.FENEP`
* `examples/quick_tour.py` and `examples/kaggle_quick_tour.ipynb`
* 0.4.1: `aq.data_alarm` (certified data/model consistency test, Newtonian); experimental `aq.inverse`, `aq.inverse_scan`

### Changes in 0.3.1

* Training sampler: the band of extra samples around an obstacle is now weighted by the exact area of its intersection with the domain (previously overweighted near walls). The certificate was never affected, only the training objective.
* `benchmarks/`: reproducible comparison with Deep Ritz, PINNs and finite elements.

### Changes in 0.3

Corner exponent floors (Lemmas 3.1, 3.2), vertex data check (Lemma 4.2), no-slip vertex blending, deterministic quadrature replacing Monte Carlo in the certificate, rewritten rheology with guaranteed upper bounds for implicit conjugates, new laws (Carreau-Yasuda, Williamson), developed profiles for every law, certified power and pressure drop for Stokes flow (Thm 6.4, Cor. 6.5), regime-aware summary, and a full test suite.

---

## 15. Citing Aequa

If you use Aequa in academic work, please cite:

```bibtex
@misc{bukhari2026aequa,
  author = {Bukhari, M. Javed},
  title  = {Aequa: physics-informed neural networks with error bounds for non-Newtonian flows},
  year   = {2026},
  note   = {Preprint, SSRN}
}

@misc{bukhari2026gap,
  author = {Bukhari, M. Javed},
  title  = {Sharp and computable primal-dual gap certificates for incompressible power-law flow},
  year   = {2026},
  doi    = {10.5281/zenodo.22855914},
  publisher = {Zenodo}
}
```

---

## 16. License

AGPL-3.0, see `LICENSE`. Free for study and research. For commercial licensing, contact M. Javed Bukhari (javedbukhari829@gmail.com).
