# Mathematical Model & Implementation Conventions

This document fixes the coordinate chart, units, sign conventions, notation mapping, exact metric formulas, and domain boundaries implemented in `beyond_the_event_horizon.kerr`.

---

## 1. Coordinates, Ordering, Signature, and Numerical Types

- **Coordinate system:** Boyer–Lindquist coordinates $(t, r, \theta, \phi)$.
- **Index ordering:** $(0, 1, 2, 3) \leftrightarrow (t, r, \theta, \phi)$ for all $4 \times 4$ tensors.
- **Metric signature:** $(-, +, +, +)$, matching Misner–Thorne–Wheeler (MTW), James et al. (`arXiv:1502.03808v2`), and Visser (`arXiv:0706.0622v3`). At spatial infinity ($r \to \infty$), a static observer's worldline tangent $(\partial_t)^\mu = (1, 0, 0, 0)$ satisfies $g_{\mu\nu} (\partial_t)^\mu (\partial_t)^\nu = g_{tt} \to -1 < 0$.
- **Angular units:** All numerical functions in `kerr.py` accept and compute angles ($\theta, \phi$) strictly in **radians**. Configuration files store human-readable degrees (`inclination_deg_from_spin_axis`), which callers convert explicitly via `math.radians(...)`.
- **Floating-point precision:** Reference calculations return `numpy.ndarray` objects of dtype `numpy.float64` (IEEE-754 binary64). Throughout code and tests we distinguish:
  - `np.finfo(np.float64).eps` $= 2^{-52} \approx 2.220446049250313 \times 10^{-16}$ (spacing between `1.0` and the next larger `float64`).
  - Round-to-nearest unit roundoff $u = \tfrac{1}{2}\varepsilon = 2^{-53} \approx 1.1102230246251565 \times 10^{-16}$, which equals `np.finfo(np.float64).epsneg` (spacing between `1.0` and the next smaller `float64`).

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

---

## 6. Local ZAMO / FIDO Orthonormal Frame

At any exterior off-axis event $(t, r, \theta, \phi)$ ($r > r_+(\chi)$, $\theta \in (0, \pi)$, $|\chi| < 1$), we define the **zero-angular-momentum observer** (ZAMO, also called the fiducial observer or FIDO in James et al. `arXiv:1502.03808v2`, Sec. 2.1 & App. A.1) directly from $g_{\mu\nu}$ and $g^{\mu\nu}$:

- **Frame-dragging angular velocity & lapse:**
  $$\omega = \frac{d\phi}{dt} = -\frac{g_{t\phi}}{g_{\phi\phi}} = \frac{2 r \chi}{A}, \qquad \alpha = \frac{1}{\sqrt{-g^{tt}}} = \sqrt{\frac{\Sigma \Delta}{A}} > 0.$$
- **ZAMO four-velocity ($e_{(\hat{t})}^{\ \ \ \ \mu} = u^\mu$):**
  $$u^\mu = \frac{1}{\alpha}(1,\, 0,\, 0,\, \omega), \qquad u_\mu = g_{\mu\nu} u^\nu = (-\alpha,\, 0,\, 0,\, 0).$$
  Thus $g_{\mu\nu} u^\mu u^\nu = -1$, $u^t > 0$, and the observer's covariant axial angular momentum vanishes identically: $u_\phi = 0$.
- **Spatial orthonormal triad:**
  $$e_{(\hat{r})}^{\ \ \ \ \mu} = \left(0,\, \frac{1}{\sqrt{g_{rr}}},\, 0,\, 0\right), \quad e_{(\hat{\theta})}^{\ \ \ \ \mu} = \left(0,\, 0,\, \frac{1}{\sqrt{g_{\theta\theta}}},\, 0\right), \quad e_{(\hat{\phi})}^{\ \ \ \ \mu} = \left(0,\, 0,\, 0,\, \frac{1}{\sqrt{g_{\phi\phi}}}\right).$$
  Together $\{e_{(\hat{t})}, e_{(\hat{r})}, e_{(\hat{\theta})}, e_{(\hat{\phi})}\}$ satisfy $g_{\mu\nu} e_{(\hat{a})}^{\ \ \ \ \mu} e_{(\hat{b})}^{\ \ \ \ \nu} = \eta_{(\hat{a})(\hat{b})} = \mathrm{diag}(-1, +1, +1, +1)$.
- **Observer distinctions:**
  - Unlike a **static observer** ($u_{\mathrm{stat}}^\mu \propto (1, 0, 0, 0)$, fixed at constant $\phi$, which exists only outside the stationary-limit surface $r > r_E^+(\theta)$), the ZAMO co-rotates with spacetime frame dragging at $d\phi/dt = \omega$ and remains timelike throughout the entire exterior domain $r > r_+(\chi)$, including inside the exterior ergoregion.
  - Unlike a **free-falling (geodesic) camera** ($u^\nu \nabla_\nu u^\mu = 0$), a ZAMO has nonzero four-acceleration to remain at fixed $(r, \theta)$ and differs in velocity from an orbiting camera, so relativistic aberration differs between ZAMO, static, Carter-tetrad, and geodesic observers.

---

## 7. Diagnostic Pinhole Camera & Backward Photon Initialization

### Diagnostic Camera Defaults (Proposed Diagnostic Settings Only)

- Observation event: $t_{\mathrm{O}} = 0$, $r_{\mathrm{O}} = 100\,r_g$, $\theta_{\mathrm{O}} = 60^\circ = \pi/3\;\mathrm{rad}$, $\phi_{\mathrm{O}} = 0$.
- Local camera axes inside the ZAMO spatial frame:
  - **Optical axis (forward into scene):** $\mathbf{e}_{\mathrm{forward}} = -\mathbf{e}_{(\hat{r})}$ (radially inward toward the black hole).
  - **Screen-up:** $\mathbf{e}_{\mathrm{up}} = -\mathbf{e}_{(\hat{\theta})}$ (northward on the observer's sky, toward the $+\hat{z}$ spin axis $\theta = 0$).
  - **Screen-right:** $\mathbf{e}_{\mathrm{right}} = \mathbf{e}_{\mathrm{forward}} \times \mathbf{e}_{\mathrm{up}} = +\mathbf{e}_{(\hat{\phi})}$ (increasing $\phi$). Thus $\{\mathbf{e}_{\mathrm{right}}, \mathbf{e}_{\mathrm{up}}, -\mathbf{e}_{\mathrm{forward}}\}$ is right-handed; for $\chi > 0$, the side of the black hole rotating **toward** the camera lies on **screen-left** ($x_{\mathrm{cam}} < 0$).
- **Raster & FOV mapping:** Top-left pixel `(row=0, col=0)`, pixel centers `(col + 0.5, row + 0.5)`, vertical field of view $\mathrm{VFOV} = 10^\circ$, square pixels with aspect ratio $W/H$ (16:9 for $32 \times 18$ or $64 \times 36$):
  $$t_y = \tan\left(\frac{\mathrm{VFOV}}{2}\right), \quad t_x = \frac{W}{H} t_y, \quad x_{\mathrm{cam}}(j) = \left(\frac{2(j + 0.5)}{W} - 1\right) t_x, \quad y_{\mathrm{cam}}(i) = \left(1 - \frac{2(i + 0.5)}{H}\right) t_y,$$
  $$\mathbf{n}(i, j) = \frac{\mathbf{e}_{\mathrm{forward}} + x_{\mathrm{cam}}(j)\,\mathbf{e}_{\mathrm{right}} + y_{\mathrm{cam}}(i)\,\mathbf{e}_{\mathrm{up}}}{\sqrt{1 + x_{\mathrm{cam}}(j)^2 + y_{\mathrm{cam}}(i)^2}}.$$

### Backward-Tracing Photon Convention

1. $\mathbf{n} = (n^{(\hat{r})}, n^{(\hat{\theta})}, n^{(\hat{\phi})})$ is the unit spatial direction pointing **from the camera into the scene**.
2. The physical photon arriving at the camera travels in spatial direction $-\mathbf{n}$ and is **future-directed** with positive ZAMO-measured energy $E_{\mathrm{loc}} = -p_\mu u^\mu = p^{(\hat{t})} = 1$:
   $$p^{(\hat{a})} = (1,\; -n^{(\hat{r})},\; -n^{(\hat{\theta})},\; -n^{(\hat{\phi})}).$$
3. Transform to contravariant coordinate components $p^\mu = e_{(\hat{a})}^{\ \ \ \ \mu} p^{(\hat{a})}$ and lower the index with $g_{\mu\nu}$ to obtain canonical covariant momenta $p_\mu = g_{\mu\nu} p^\nu = (p_t, p_r, p_\theta, p_\phi)$.
4. Because $E_{\mathrm{loc}} = 1$, the Killing conserved energy at infinity is
   $$E = -p_t = \alpha - \omega \sqrt{g_{\phi\phi}}\, n^{(\hat{\phi})},$$
   which does **not** equal $1$ in general (unlike papers such as James et al. Eq. A.11 that normalize $-p_t = 1$ and let $E_F \ne 1$).
5. Integrate Hamilton's equations toward **decreasing affine parameter** ($\lambda$ from $0$ toward $-\lambda_{\max} < 0$), tracing the physical future-directed ray backward in coordinate time ($dt = p^t d\lambda < 0$) toward its source or capture.

---

## 8. Hamiltonian Null-Geodesic Equations & Conserved Quantities

With 8-component state vector $y = (t, r, \theta, \phi, p_t, p_r, p_\theta, p_\phi)$:

$$H(x, p) = \frac{1}{2} g^{\mu\nu}(r, \theta)\, p_\mu p_\nu = 0,$$

$$\frac{dx^\mu}{d\lambda} = g^{\mu\nu} p_\nu, \qquad \frac{dp_\mu}{d\lambda} = -\frac{1}{2}\left(\frac{\partial g^{\alpha\beta}}{\partial x^\mu}\right) p_\alpha p_\beta.$$

Because $g^{\alpha\beta}$ is independent of $t$ and $\phi$, $dp_t/d\lambda = 0$ and $dp_\phi/d\lambda = 0$ hold identically by construction, so constancy of $E_{\mathrm{ph}} = -p_t$ and $L_z = p_\phi$ does not by itself validate numerical integration of $(r, \theta, p_r, p_\theta)$. Independent invariant checks along trajectories therefore monitor **sampled maxima across accepted solver knots** (plus any interpolated disk-hit event):

1. **Null Hamiltonian residual (absolute and term-sum normalized):**
   - Absolute residual: $|H(x(\lambda_k), p(\lambda_k))|$ (since exact $H = 0$).
   - Normalized residual (`normalized_hamiltonian_error`, `_hamiltonian_and_scale`):
     $$\epsilon_{H,\mathrm{norm}} = \frac{|H|}{\max\!\bigl(1,\; \tfrac{1}{2}|g^{tt} p_t^2| + |g^{t\phi} p_t p_\phi| + \tfrac{1}{2}|g^{rr} p_r^2| + \tfrac{1}{2}|g^{\theta\theta} p_\theta^2| + \tfrac{1}{2}|g^{\phi\phi} p_\phi^2|\bigr)},$$
     which accounts for $O(\Delta^{-1})$ growth of individual cancelling terms near the horizon buffer.
2. **Unnormalized Carter constant (`scaled_carter_drift`):**
   $$Q = p_\theta^2 + \cos^2\theta \left(\frac{L_z^2}{\sin^2\theta} - \chi^2 E_{\mathrm{ph}}^2\right), \qquad \epsilon_Q = \frac{|Q(\lambda_k) - Q(0)|}{\max\!\bigl(1,\; |Q(0)|,\; E_{\mathrm{ph}}^2\bigr)},$$
   avoiding division by zero when $Q(0) = 0$ (e.g., equatorial rays with $p_\theta = 0$). Energy-normalized impact parameters used in separated radial-potential checks ($R(r) = r^4 + (\chi^2 - b^2 - q)r^2 + 2[(b - \chi)^2 + q]r - \chi^2 q$) are $b = L_z / E_{\mathrm{ph}}$ and $q = Q / E_{\mathrm{ph}}^2$.
3. **Sampled knot minimum radius vs. root-localized radial turning point:**
   - `min_radius` records $\min_k r(\lambda_k)$ over discrete accepted `DOP853` step knots and therefore differs from a continuous periapsis by $O(\Delta\lambda^2)$.
   - `turning_point_radius` localizes $p_r(\lambda_*) = 0$ ($dr/d\lambda = g^{rr} p_r = 0$, inward-to-outward bounce during backward tracing) via continuous event root-finding on the 7th-order `DOP853` interpolant.

---

## 9. Equatorial Circular Geodesic Orbits & ISCO

For massive gas elements in circular equatorial geodesic motion ($\theta = \pi/2$, $dr = d\theta = 0$), black-hole spin $\chi \in (-1, 1)$ is kept separate from the disk's azimuthal orbital direction $s \in \{+1, -1\}$ ($s = +1$ for $d\phi/dt > 0$, $s = -1$ for $d\phi/dt < 0$). Defining the signed spin-orbit alignment $\chi_{\mathrm{eff}} \equiv s \chi$ ($\chi_{\mathrm{eff}} > 0$ prograde/co-rotating, $\chi_{\mathrm{eff}} < 0$ retrograde/counter-rotating):

- **Innermost stable circular orbit (`kerr_isco_radius`):**
  $$Z_1 = 1 + (1 - \chi^2)^{1/3}\Bigl[(1 + \chi_{\mathrm{eff}})^{1/3} + (1 - \chi_{\mathrm{eff}})^{1/3}\Bigr], \qquad Z_2 = \sqrt{3\chi^2 + Z_1^2},$$
  $$r_{\mathrm{ISCO}}(\chi, s) = 3 + Z_2 - \mathrm{sign}(\chi_{\mathrm{eff}})\sqrt{(3 - Z_1)(3 + Z_1 + 2 Z_2)} \quad (= 6 \text{ for } \chi = 0).$$
- **Coordinate angular velocity & future-directed emitter 4-velocity ($r \ge r_{\mathrm{ISCO}}$):**
  $$\Omega_s(r; \chi) = \frac{d\phi}{dt} = \frac{s}{r^{3/2} + \chi_{\mathrm{eff}}}, \qquad u_{\mathrm{emit}}^\mu = u_{\mathrm{emit}}^t (1, 0, 0, \Omega_s),$$
  $$u_{\mathrm{emit}}^t = \frac{1}{\sqrt{-g_{tt} - 2 g_{t\phi}\Omega_s - g_{\phi\phi}\Omega_s^2}} = \frac{1 + \chi_{\mathrm{eff}} r^{-3/2}}{\sqrt{1 - 3/r + 2\chi_{\mathrm{eff}} r^{-3/2}}} > 0.$$
- **Disk-particle specific energy & specific angular momentum (distinct from photon $E_{\mathrm{ph}}, L_z$):**
  $$\tilde{E}_{\mathrm{disk}} = -u_{\mathrm{emit},t} = \frac{1 - 2/r + \chi_{\mathrm{eff}} r^{-3/2}}{\sqrt{1 - 3/r + 2\chi_{\mathrm{eff}} r^{-3/2}}}, \qquad \tilde{L}_{\mathrm{disk}} = u_{\mathrm{emit},\phi} = s\,\frac{r^{1/2}(1 - 2\chi_{\mathrm{eff}} r^{-3/2} + \chi^2 r^{-2})}{\sqrt{1 - 3/r + 2\chi_{\mathrm{eff}} r^{-3/2}}},$$
  satisfying $g_{\mu\nu} u_{\mathrm{emit}}^\mu u_{\mathrm{emit}}^\nu = -1$ and $\tilde{E}_{\mathrm{disk}} - \Omega_s \tilde{L}_{\mathrm{disk}} = 1 / u_{\mathrm{emit}}^t$.

---

## 10. Novikov–Thorne / Page–Thorne Relativistic Thin-Disk Flux & Thermal Emission

For a steady, axisymmetric, optically thick, geometrically thin equatorial disk on $[r_{\mathrm{in}}, r_{\mathrm{out}}]$ with $r_{\mathrm{in}} \ge r_{\mathrm{ISCO}}(\chi, s)$ and zero inner-boundary torque:

- **Near-equatorial cylindrical determinant:** In cylindrical coordinates $(t, r, z = r\cos\theta, \phi)$ at $\theta = \pi/2$, $g_{zz} = 1$ and the 3-metric $(t, r, \phi)$ determinant satisfies $-G = \alpha^2 g_{rr} g_{\phi\phi} = r^2 \implies \sqrt{-G} = r$ in normalized $r_g$ units (distinct from the full 4D Boyer–Lindquist $\sqrt{-\det g_{\mu\nu}} = \Sigma\sin\theta = r^2$).
- **Emitted radiative energy flux per disk face (`W m^-2`):**
  $$F(r) = \frac{\dot{M} c^2}{4\pi r_g^2}\, F_{\mathrm{dimless}}(r), \qquad F_{\mathrm{dimless}}(r) = \frac{-d\Omega_s / dr}{(\tilde{E}_{\mathrm{disk}} - \Omega_s \tilde{L}_{\mathrm{disk}})^2\, r} \int_{r_{\mathrm{in}}}^{r} \bigl(\tilde{E}_{\mathrm{disk}}(\rho) - \Omega_s(\rho)\tilde{L}_{\mathrm{disk}}(\rho)\bigr)\frac{d\tilde{L}_{\mathrm{disk}}}{d\rho}\, d\rho.$$
  At $r = r_{\mathrm{in}}$, $F(r_{\mathrm{in}}) = 0$; for $r \gg r_{\mathrm{in}}$, $F(r) \to \frac{3 G M \dot{M}}{8\pi r_{\mathrm{phys}}^3}\bigl(1 - \sqrt{r_{\mathrm{in}} / r}\bigr)$.
- **Effective temperature, Planck intensity, & bolometric intensity:**
  $$T_{\mathrm{eff}}(r) = \left(\frac{F(r)}{\sigma_{\mathrm{SB}}}\right)^{1/4}, \qquad T_{\mathrm{col}}(r) = f_{\mathrm{col}} T_{\mathrm{eff}}(r),$$
  $$I_{\nu,\mathrm{emit}}(\nu_{\mathrm{emit}}) = \frac{1}{f_{\mathrm{col}}^4}\,\frac{2 h \nu_{\mathrm{emit}}^3 / c^2}{\exp\!\bigl(h \nu_{\mathrm{emit}} / (k_{\mathrm{B}} T_{\mathrm{col}})\bigr) - 1}, \qquad I_{\mathrm{bol,emit}}(r) = \int_0^\infty I_{\nu,\mathrm{emit}}(\nu)\,d\nu = \frac{F(r)}{\pi}.$$

---

## 11. Equatorial Ray Intersections, Frequency Shifts, and Observed Specific Intensity

- **Opaque equatorial intersection rule:** Along each backward-traced ray ($\lambda: 0 \to -\lambda_{\max}$), roots of $\theta(\lambda) - \pi/2 = 0$ are bracketed on sub-intervals of `DOP853`'s 7th-order dense output and refined via `brentq`. Crossings with $r < r_{\mathrm{in}}$ (inner hole) or $r > r_{\mathrm{out}}$ increment `prior_equatorial_crossings` and continue tracing (preserving indirect lensed images). Tracing stops at the **first** material hit $r_{\mathrm{in}} \le r \le r_{\mathrm{out}}$; foreground disk hits are never masked by the vacuum horizon shadow.
- **Relativistic frequency shift $g$:** Evaluated from actual 4-velocities at the finite-distance ZAMO camera and the equatorial emitter:
  $$g = \frac{\nu_{\mathrm{obs}}}{\nu_{\mathrm{emit}}} = \frac{-(p_\mu u_{\mathrm{obs}}^\mu)\big|_{\mathrm{obs}}}{-(p_\mu u_{\mathrm{emit}}^\mu)\big|_{\mathrm{emit}}} > 0.$$
- **Liouville transformations ($I_\nu / \nu^3 = \mathrm{const.}$ in vacuum):**
  $$I_{\nu,\mathrm{obs}}(\nu_{\mathrm{obs}}) = g^3\, I_{\nu,\mathrm{emit}}(\nu_{\mathrm{obs}} / g), \qquad I_{\mathrm{bol,obs}} = g^4\, I_{\mathrm{bol,emit}} = g^4\,\frac{F(r_{\mathrm{hit}})}{\pi}.$$

---

## 12. Batched Integration, Exact Crossing Scheduling, and Sub-Pixel Sampling

- **Batched DOP853 (`batch.py`):** States of many rays form an `(n, 9)` array (the 8 Hamiltonian variables plus Mino time $\sigma$ with $d\sigma/d\lambda = 1/\Sigma = g^{\theta\theta}$) advanced together with the SciPy `DOP853` Butcher tableau (`scipy.integrate._ivp.dop853_coefficients`), the SciPy error norm $\|e\| = |h|\,\|e_5\|^2 / \sqrt{(\|e_5\|^2 + 0.01\|e_3\|^2)\, n}$ with scale $a_{\mathrm{tol}} + r_{\mathrm{tol}}\max(|y|, |y_{\mathrm{new}}|)$, and the same per-ray step controller (safety $0.9$, factors $[0.2, 10]$, exponent $-1/8$). The right-hand side is the reference `_inverse_and_partials_scalar` evaluated element-wise.
- **Polar crossing schedule (exact):** With $u = \cos\theta$, $(du/d\sigma)^2 = Q - (Q + L_z^2 - \chi^2 E^2)u^2 - \chi^2E^2u^4 = (u_+^2 - u^2)(\alpha + \chi^2E^2u^2)$, where $u_+^2 = 2Q/(B + \sqrt{B^2 + 4\chi^2E^2Q})$, $B = Q + L_z^2 - \chi^2E^2$, $\alpha = Q/u_+^2$. Substituting $u = u_+\sin\varphi$ gives $d\sigma = d\varphi/\sqrt{\alpha + \chi^2E^2u_+^2\sin^2\varphi}$, so the Mino time between successive equatorial crossings is $P = 2K(m)/\sqrt{\alpha}$ and from $\theta_0$ to the plane is $F(\varphi_0 \mid m)/\sqrt{\alpha}$ with $m = -\chi^2E^2u_+^2/\alpha$ and $\varphi_0 = \operatorname{atan2}(|u_0|, \sqrt{\sin^2\theta_0\, p_\theta^2/(\alpha + \chi^2E^2u_0^2)})$ (avoiding the ill-conditioned $\arcsin$ at a turning point). With $\tau = -\sigma$ increasing along backward tracing, crossings occur at $\tau_n = \tau_1 + nP$ ($\tau_1 = F$ if the ray approaches the plane, else $2K/\sqrt{\alpha} - F$); $Q \le 0$ rays never cross. Each accepted step owns the crossings with $\tau_a < \tau_n \le \tau_b$ (half-open, so boundary roots count once). Verified against direct quadrature to ~1e-12 relative.
- **Crossing localization:** For each owned $\tau_n$ in backward order: (A) bracketed Newton on the step fraction $s$ for $\tau(s) = \tau_n$ (monotone; $d\tau/ds = |h|/\Sigma$), each trial a fresh `DOP853` sub-step from the step start; (B) Newton on $\theta(s) = \pi/2$ ($d\theta/ds = h\, g^{\theta\theta}p_\theta$) restricted to a quarter Mino period around (A), where $\theta - \pi/2$ is monotone. Non-convergence, a residual $|\theta(\tau_n) - \pi/2|$ above the recorded tolerance, or an endpoint-parity mismatch triggers the stricter fallback and then `UNRESOLVED_CROSSING`. Grazing rays ($\sqrt{Q} \le 10^{-12}$) use (A) only and are reported unsupported on the disk, as in the reference. The disk-hit momentum keeps the exact conserved $p_t, p_\phi$ of the initial state.
- **Sub-pixel sampling:** For a camera of $W \times H$ pixels, the camera of $kW \times kH$ pixels with the same field of view has tangent-plane pixel centers $x = x_0 + ((j + \tfrac12)/k - \tfrac12)\,\Delta x$, $y = y_0 - ((i + \tfrac12)/k - \tfrac12)\,\Delta y$ for $i, j \in \{0, \dots, k-1\}$, i.e. exactly the stratified sub-cell centers of each base pixel. The supersampled pixel value is $\bar I = k^{-2} \sum_{i,j} I_{\mathrm{bol,obs}}(x_{ij}, y_{ij})$ (box filter over the pixel footprint in the tangent plane).
