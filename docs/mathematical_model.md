# Mathematical Model & Implementation Conventions

This document fixes the coordinate chart, units, sign conventions, notation mapping, exact metric formulas, and domain boundaries implemented in `beyond_the_event_horizon.kerr`.

---

## 1. Coordinates, Ordering, Signature, and Numerical Types

- **Coordinate system:** Boyer–Lindquist coordinates $(t, r, \theta, \phi)$.
- **Index ordering:** $(0, 1, 2, 3) \leftrightarrow (t, r, \theta, \phi)$ for all $4 \times 4$ tensors.
- **Metric signature:** $(-, +, +, +)$, matching Misner–Thorne–Wheeler (MTW), James et al. (`arXiv:1502.03808v2`), and Visser (`arXiv:0706.0622v3`). At spatial infinity ($r \to \infty$), a static observer's worldline tangent $(\partial_t)^\mu = (1, 0, 0, 0)$ satisfies $g_{\mu\nu} (\partial_t)^\mu (\partial_t)^\nu = g_{tt} \to -1 < 0$.
- **Angular units:** All numerical functions in `kerr.py` accept and compute angles ($\theta, \phi$) strictly in **radians**. Configuration files store human-readable degrees (`inclination_deg_from_spin_axis`), which callers convert explicitly via `math.radians(...)`.
- **Floating-point precision:** Reference calculations return `numpy.ndarray` objects of shape `(4, 4)` and dtype `numpy.float64` (IEEE-754 binary64).

---

## 2. Normalized Units & Spin Parameter Conventions

### Gravitational Length and Time Scales

For a black hole of physical mass $M$:

$$r_g = \frac{G M}{c^2}, \qquad t_g = \frac{G M}{c^3} = \frac{r_g}{c}.$$

Inside the geometry functions, coordinates are dimensionless and normalized by $r_g$ and $t_g$:

$$r \equiv \frac{r_{\mathrm{phys}}}{r_g}, \qquad t \equiv \frac{t_{\mathrm{phys}}}{t_g}.$$

In these normalized units, the dimensionless mass parameter equals unity ($M_{\mathrm{norm}} = 1$).

### Dimensionless Spin $\chi$ vs. Dimensional Spin $a$

Let $J$ be the black hole's angular momentum component along the reference polar axis ($\theta = 0$):

- **Dimensional Kerr spin parameter (SI length):**
  $$a_{\mathrm{SI}} = \frac{J}{M c} \quad [\mathrm{m}].$$
  *(Note: In geometrized $G = c = 1$ literature such as Visser Eq. (57), $m = G M / c^2$ and $a = J / (M c)$ both carry dimensions of length, while in $G = c = M = 1$ literature such as James et al. Eq. (A.2), $a$ is already normalized by $r_g$.)*
- **Dimensionless spin parameter ($\chi$):**
  $$\chi = \frac{c J}{G M^2} = \frac{a_{\mathrm{SI}}}{r_g}.$$

We use $\chi$ exclusively in normalized equations so $a_{\mathrm{SI}}$ and $\chi$ are never mixed silently.

### Sign Convention for Signed Spin $\chi$

The polar angle $\theta \in [0, \pi]$ is measured from the $+\hat{z}$ reference axis, and $\phi$ increases counter-clockwise around $+\hat{z}$ (right-handed spherical orientation):

- **$\chi > 0$:** Angular momentum aligned with $+\hat{z}$ (black hole rotates toward increasing $\phi$; frame-dragging angular velocity $\omega = -g_{t\phi} / g_{\phi\phi} > 0$, so $g_{t\phi} < 0$ off-axis for $r > 0$).
- **$\chi = 0$:** Non-rotating Schwarzschild black hole ($g_{t\phi} = 0$, $\omega = 0$).
- **$\chi < 0$:** Angular momentum anti-aligned with $+\hat{z}$ (black hole rotates toward decreasing $\phi$; $\omega < 0$, so $g_{t\phi} > 0$ off-axis for $r > 0$).

---

## 3. Auxiliary Functions & Source Notation Mapping

In normalized coordinates ($M_{\mathrm{norm}} = 1$), this codebase defines:

$$\Sigma(r, \theta; \chi) = r^2 + \chi^2 \cos^2\theta$$

$$\Delta(r; \chi) = r^2 - 2r + \chi^2$$

$$A(r, \theta; \chi) = (r^2 + \chi^2)^2 - \chi^2 \Delta \sin^2\theta = \Sigma \left(r^2 + \chi^2 + \frac{2 r \chi^2 \sin^2\theta}{\Sigma}\right)$$

| Quantity (Normalized $M=1$) | This Implementation | James et al. (`1502.03808v2`, App. A.1) | Visser (`0706.0622v3`, Sec. 5, $m=1$) |
| :--- | :--- | :--- | :--- |
| Dimensionless spin | $\chi$ | $a$ | $a / m$ (with $m = 1$) |
| $r^2 + \chi^2 \cos^2\theta$ | $\Sigma$ | $\rho^2$ | $r^2 + a^2 \cos^2\theta$ |
| $r^2 - 2r + \chi^2$ | $\Delta$ | $\Delta$ | $r^2 - 2mr + a^2$ |
| $(r^2 + \chi^2)^2 - \chi^2 \Delta \sin^2\theta$ | $A$ | $\Sigma^2$ | $(r^2 + a^2)\Sigma + 2 m r a^2 \sin^2\theta$ |
| Polar cosine $\cos\theta$ | $\cos\theta$ | $\cos\theta$ | $\cos\theta$ *(denoted $\chi$ in Visser Sec. 6 only)* |

---

## 4. Horizons, Stationary-Limit Surface, and Metric Components

### Outer Event Horizon Coordinate Radius

Solving $\Delta(r; \chi) = r^2 - 2r + \chi^2 = 0$ yields $r_\pm = 1 \pm \sqrt{1 - \chi^2}$. The normalized outer event horizon radius is:

$$r_+(\chi) = 1 + \sqrt{1 - \chi^2} \qquad (|\chi| < 1).$$

### Outer Stationary-Limit (Ergosurface) Coordinate Radius

Solving $g_{tt} = 0 \iff r^2 - 2r + \chi^2 \cos^2\theta = 0$ yields $r_E^\pm(\theta; \chi) = 1 \pm \sqrt{1 - \chi^2 \cos^2\theta}$. The normalized outer stationary-limit radius is:

$$r_E^+(\theta; \chi) = 1 + \sqrt{1 - \chi^2 \cos^2\theta} \qquad (|\chi| < 1,\; \theta \in [0, \pi]).$$

For $0 < |\chi| < 1$, $r_+(\chi) \le r_E^+(\theta; \chi) \le 2$, with $r_E^+ = r_+$ at the poles ($\theta = 0, \pi$) and $r_E^+ = 2$ on the equator ($\theta = \pi/2$). In the exterior ergoregion $r_+(\chi) < r < r_E^+(\theta; \chi)$, $g_{tt} > 0$ even though the full 4-metric remains Lorentzian with signature $(-, +, +, +)$.

### Covariant Kerr Metric $g_{\mu\nu}$

The Boyer–Lindquist line element $ds^2 = g_{\mu\nu} dx^\mu dx^\nu$ contains the cross-term $2 g_{t\phi}\, dt\, d\phi = -\frac{4 r \chi \sin^2\theta}{\Sigma}\, dt\, d\phi$. Dividing that mixed coefficient by $2$ gives the symmetric off-diagonal tensor entries $g_{t\phi} = g_{\phi t}$:

$$g_{tt} = -\left(1 - \frac{2r}{\Sigma}\right), \qquad g_{t\phi} = g_{\phi t} = -\frac{2 r \chi \sin^2\theta}{\Sigma},$$

$$g_{rr} = \frac{\Sigma}{\Delta}, \qquad g_{\theta\theta} = \Sigma, \qquad g_{\phi\phi} = \left(r^2 + \chi^2 + \frac{2 r \chi^2 \sin^2\theta}{\Sigma}\right) \sin^2\theta = \frac{A \sin^2\theta}{\Sigma},$$

with $g_{tr} = g_{rt} = g_{t\theta} = g_{\theta t} = g_{r\theta} = g_{\theta r} = g_{r\phi} = g_{\phi r} = g_{\theta\phi} = g_{\phi\theta} = 0$.

The determinant of $g_{\mu\nu}$ is:

$$\det(g_{\mu\nu}) = -\Sigma^2 \sin^2\theta.$$

### Analytic Contravariant (Inverse) Kerr Metric $g^{\mu\nu}$

Using the exact algebraic identity $(\Sigma - 2r) A = \Sigma^2 \Delta - 4 r^2 \chi^2 \sin^2\theta$, the $2 \times 2$ $(t, \phi)$ block has determinant $D_{t\phi} = g_{tt} g_{\phi\phi} - g_{t\phi}^2 = -\Delta \sin^2\theta$. Inverting the $(t, \phi)$ block and the diagonal $(r, \theta)$ entries gives:

$$g^{tt} = -\frac{A}{\Sigma \Delta} = -\frac{(r^2 + \chi^2)^2 - \chi^2 \Delta \sin^2\theta}{\Sigma \Delta}, \qquad g^{t\phi} = g^{\phi t} = -\frac{2 r \chi}{\Sigma \Delta},$$

$$g^{rr} = \frac{\Delta}{\Sigma}, \qquad g^{\theta\theta} = \frac{1}{\Sigma}, \qquad g^{\phi\phi} = \frac{\Delta - \chi^2 \sin^2\theta}{\Sigma \Delta \sin^2\theta},$$

with all remaining off-diagonal components equal to zero.

---

## 5. Supported Domains & Coordinate Singularities

1. **Non-extremal spin restriction ($|\chi| < 1$):**
   - Extremal Kerr ($|\chi| = 1$, where $r_+ = r_- = 1$ and $\Delta = (r - 1)^2$ has a double root) and super-extremal Kerr ($|\chi| > 1$, naked ring singularity without an event horizon) are rejected as an **implementation scope restriction** for this milestone, not because the mathematical Kerr family lacks an extremal limit.
2. **Exterior radial domain ($r > r_+(\chi)$):**
   - Boyer–Lindquist coordinates have a coordinate singularity at the horizons $r = r_\pm$ where $\Delta = 0$ ($g_{rr}$, $g^{tt}$, $g^{t\phi}$, and $g^{\phi\phi}$ diverge even though curvature invariants remain finite) and do **not** smoothly cross the event horizon. Metric evaluation is restricted strictly to $r > r_+(\chi)$ (also verifying $\Delta > 0$ in `float64` without clamping).
3. **Polar axis domain ($\theta \in (0, \pi)$ vs. $\theta \in [0, \pi]$):**
   - On the rotation axis ($\theta = 0$ and $\theta = \pi$), $\sin\theta = 0$, causing $g_{\phi\phi} = g_{t\phi} = 0$ and $\det(g_{\mu\nu}) = 0$. This standard spherical-polar coordinate degeneracy makes the $4 \times 4$ coordinate metric non-invertible ($g^{\phi\phi}$ contains $\sin^2\theta$ in its denominator).
   - Accordingly, `kerr_metric_covariant` and `kerr_metric_inverse` require $\theta \in (0, \pi)$ (with $\sin\theta > 0$ in `float64` and **no** denominator clamping), whereas `outer_stationary_limit_radius(theta, chi)` remains regular and supported on the closed interval $\theta \in [0, \pi]$, and `outer_horizon_radius(chi)` is angle-independent.
