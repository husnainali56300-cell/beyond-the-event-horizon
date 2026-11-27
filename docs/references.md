# Scientific References & Equation Provenance

This document records the primary scientific literature and metrological standards verified directly from original author sources for the `beyond-the-event-horizon` Kerr geometry foundation.

---

## 1. Primary Spacetime & Relativistic Lensing Sources

### Source A — James, von Tunzelmann, Franklin, and Thorne (2015)

- **Authors:** Oliver James, Eugénie von Tunzelmann, Paul Franklin, and Kip S. Thorne
- **Title:** *Gravitational Lensing by Spinning Black Holes in Astrophysics, and in the Movie Interstellar*
- **Journal:** *Classical and Quantum Gravity* **32** (2015) 065001
- **DOI:** `10.1088/0264-9381/32/6/065001`
- **arXiv Identifier & Verified Version:** `arXiv:1502.03808v2` [gr-qc] (submitted 12 Feb 2015; v2 revised 16 Feb 2015; 47 PDF pages; LaTeX source `BHLensRev1.tex`)
- **Verified Sections & Equation Locations:**
  - **Section 1.2 (p. 5):** Geometrized units ($G = c = 1$) and Misner–Thorne–Wheeler (MTW) metric signature $(-, +, +, +)$.
  - **Section 2.1 (pp. 6–7):** Adoption of Boyer–Lindquist coordinates $(t, r, \theta, \phi)$ and fiducial observer (FIDO) orthonormal spatial triad.
  - **Section 4.2 (pp. 28–29) & Appendix A.1 Footnote § (p. 30):** Explicit statement that Boyer–Lindquist coordinates do not extend smoothly across the event horizon (descending into the horizon requires horizon-penetrating coordinates such as ingoing Kerr coordinates).
  - **Appendix A.1, Eq. (A.1) (p. 30):** 3+1 ADM form of the Kerr line element in normalized mass units ($M = 1$):
    $$ds^2 = -\alpha^2 dt^2 + (\rho^2 / \Delta)\, dr^2 + \rho^2 d\theta^2 + \varpi^2 (d\phi - \omega\, dt)^2.$$
  - **Appendix A.1, Eq. (A.2) (pp. 30–31):** Auxiliary functions (with $M = 1$ and dimensionless spin denoted $a$ in their $M = 1$ units):
    $$\rho = \sqrt{r^2 + a^2 \cos^2\theta}, \quad \Delta = r^2 - 2r + a^2, \quad \Sigma_{\text{J15}} = \sqrt{(r^2 + a^2)^2 - a^2 \Delta \sin^2\theta},$$
    $$\alpha = \frac{\rho\sqrt{\Delta}}{\Sigma_{\text{J15}}}, \quad \omega = \frac{2 a r}{\Sigma_{\text{J15}}^2}, \quad \varpi = \frac{\Sigma_{\text{J15}} \sin\theta}{\rho}.$$
  - **Appendix A.1, Eq. (A.15) (p. 33):** Super-Hamiltonian null geodesic equations encoding the contravariant inverse metric coefficients $g^{rr} = \Delta / \rho^2$ and $g^{\theta\theta} = 1 / \rho^2$.
  - **Appendix A.1, Eqs. (A.3)–(A.6), (A.11)–(A.14) (pp. 31–32):** FIDO orthonormal spatial basis $\{\mathbf{e}_{\hat{r}}, \mathbf{e}_{\hat{\theta}}, \mathbf{e}_{\hat{\phi}}\}$ [Eq. (A.3)], separated radial polynomial $R(r) = P^2 - \Delta[(b - a)^2 + q]$ and polar function $\Theta(\theta)$ [Eq. (A.4)], spherical photon orbit parameters $(b_o(r_o), q_o(r_o))$ on $[r_1, r_2]$ [Eqs. (A.5)–(A.6)], canonical photon momenta [Eqs. (A.11)–(A.12)], and radial turning-point capture/escape classification [Eqs. (A.13)–(A.14)].

### Source C — Perlick and Tsupko (2022)

- **Authors:** Volker Perlick and Oleg Yu. Tsupko
- **Title:** *Calculating black hole shadows: Review of analytical studies*
- **Journal:** *Physics Reports* **947** (2022) 1–39
- **DOI:** `10.1016/j.physrep.2021.10.004`
- **arXiv Identifier & Verified Version:** `arXiv:2105.07101v2` [gr-qc] (submitted 15 May 2021; v2 revised 25 Jan 2022; LaTeX source `review.tex`)
- **Verified Sections & Equation Locations:**
  - **Section 2, Eqs. (2), (6)–(8) (lines 194–274 of `review.tex`):** Synge (1966) escape/shadow angular radius for a static observer at radius $r_{\mathrm{O}} > 2m$ in Schwarzschild spacetime,
    $$\sin\alpha_{\mathrm{sh}}(r_{\mathrm{O}}) = \frac{3\sqrt{3}\,m\sqrt{1 - 2m / r_{\mathrm{O}}}}{r_{\mathrm{O}}},$$
    choosing $\alpha_{\mathrm{sh}} \in (0, \pi/2)$ for $r_{\mathrm{O}} > 3m$ and $\alpha_{\mathrm{sh}} = \pi - \arcsin(\dots) > \pi/2$ for $2m < r_{\mathrm{O}} < 3m$ [Eq. (7)], with photon-sphere radius $r_{\mathrm{ph}} = 3m$ and critical impact parameter $b_{\mathrm{cr}} = 3\sqrt{3}\,m$ [Eq. (8)]. Also documents why the shadow angular radius is $\approx (3\sqrt{3}/2) \approx 2.6\times$ larger than a naive Euclidean horizon estimate $2m/r_{\mathrm{O}}$, and notes the mirror reversal between a shadow (past-directed rays from observer) and a capture cross-section (future-directed rays from infinity) in rotating spacetimes.
  - **Section 3, Eqs. (17)–(26) & Example 1 Eqs. (30)–(32) (lines 397–513):** General derivation of $\sin^2\alpha_{\mathrm{sh}} = h(r_{\mathrm{ph}})^2 / h(r_{\mathrm{O}})^2$ via radial turning points.
  - **Section 4.1, Eqs. (45)–(50) (lines 635–690):** Exact finite-distance Kerr shadow parametrization via unstable spherical photon orbits $r_p \in [r_{p,\min}, r_{p,\max}]$, explicitly noting that Eqs. (45)–(50) are defined relative to Carter's standard tetrad rather than a zero-angular-momentum observer (ZAMO/FIDO), so finite-distance observer choice affects sky angles via aberration.
  - **Section 4.2, Eqs. (55)–(58) & Table 1 (lines 813–891):** Comparison of Carter-constant notations across the literature ($K$ vs. Bardeen's $Q = K - (L - aE)^2$, $\lambda = L/E$, $\eta = Q/E^2$).
  - *(Verified source typo note: Eq. (44) in `review.tex` lines 598–600 omits the factor $r$ in $2mr$ and omits $(r^2 + a^2\cos^2\vartheta)$ before $d\vartheta^2$ when restating the Kerr metric; our implementation uses the verified metric in `kerr.py`.)*

### Source D — SciPy Reference Integration & Quadrature Documentation

- **Library & Verified Version:** SciPy `1.18.1` (`scipy.integrate.solve_ivp`, `DOP853`, `OdeSolution`, `scipy.integrate.quad`, `scipy.optimize.brentq`, and `scipy.interpolate.CubicSpline`).
- **Verified Numerical Details (`scipy.integrate._ivp`, QUADPACK, & Brent root-finding):**
  - Local error control enforces `err < atol + rtol * max(|y|, |y_new|)` component-wise.
  - Event detection (`find_active_events`) evaluates sign changes from the step start `g(t_old)` to step end `g(t_new)` (`direction > 0` triggers on `g <= 0 -> g_new >= 0`; `direction < 0` triggers on `g >= 0 -> g_new <= 0`), independent of whether `t` is increasing or decreasing.
  - Intermediate Runge–Kutta stages are not constrained by terminal events; returning `NaN` when a trial stage overshoots an open coordinate boundary causes `DOP853._step_impl` to reject the step and shrink `h_abs` by `MIN_FACTOR = 0.2` without clamping singular denominators.
  - `dense_output=True` constructs a continuous 7th-order piecewise polynomial `OdeSolution` (`sol.sol`) across accepted steps; scanning internal sub-nodes of each step and refining sign changes of $\theta(\lambda) - \pi/2$ with `scipy.optimize.brentq` localizes multiple equatorial crossings without zero-length ODE restarts.
  - `scipy.integrate.quad` wraps QUADPACK adaptive Gauss–Kronrod quadrature for radial Novikov–Thorne surface-flux integrals.

### Source E — Relativistic Thin Accretion Disk Sources (Page & Thorne 1974; Bambi 2012; Li et al. 2005)

- **Page & Thorne (1974) Access Disclosure:**
  - *Citation:* Don N. Page and Kip S. Thorne, *"Disk-Accretion onto a Black Hole. I. Time-Averaged Structure of Accretion Disk"*, *Astrophysical Journal* **191**, 499–506 (1974), DOI `10.1086/152990`.
  - *Access status:* Direct download of the 1974 print-journal scan via NASA ADS (`1974ApJ...191..499P`) returned `HTTP 500` and no author TeX preprint exists on arXiv. Rather than claiming direct inspection of the inaccessible scan, all orbital, ISCO, near-equatorial determinant, flux, blackbody, and redshift equations were verified directly from the open primary LaTeX sources below (including Kip Thorne's own 2015 CQG review `arXiv:1502.03808v2`, Cosimo Bambi's `arXiv:1210.5679v2` and `arXiv:1012.2007`, and Li et al.'s `KERRBB` reference `arXiv:astro-ph/0411583v2`) and cross-checked numerically to machine precision (`~10^-15`).
- **Cosimo Bambi (2012)** — *"A code to compute the emission of thin accretion disks in non-Kerr space-times and test the nature of black hole candidates"*, *Astrophysical Journal* **761**, 174 (2012), DOI `10.1088/0004-637X/761/2/174`, **`arXiv:1210.5679v2`** (`draft2.tex` verified directly):
  - **Sec. 2, Eqs. (1)–(3) & Table 2 (lines 139–239):** Kerr specialization ($\epsilon_3 = 0$) of the Novikov–Thorne / Page–Thorne surface energy flux per disk face $\mathcal{F}(r) = \frac{\dot{M}}{4\pi M^2} F(r)$ with near-equatorial cylindrical determinant $G = -\alpha^2 g_{rr} g_{\phi\phi}$ ($\sqrt{-G} = r$ on the Kerr equatorial plane, distinct from the 4D Boyer–Lindquist determinant $\sqrt{-\det g_{\mu\nu}} = r^2$), effective temperature $\mathcal{F} = \sigma_{\mathrm{SB}} T_{\mathrm{eff}}^4$, diluted blackbody specific intensity with color factor $f_{\mathrm{col}}$, and reference Kerr ISCO radii ($6.0$, $4.2330$, $2.3209$, $1.1818\,M$).
  - **Sec. 2.1, Eqs. (4)–(7) & Sec. 3.1, Eqs. (15)–(16) (lines 294–353, 709–716):** Redshift factor $g = \nu_{\mathrm{obs}} / \nu_{\mathrm{e}}$, Liouville invariant $I_{\mathrm{obs}}(\nu) / \nu^3 = I_{\mathrm{e}}(\nu_{\mathrm{e}}) / \nu_{\mathrm{e}}^3$, and bolometric scaling $\mathcal{F}_{\mathrm{obs}} = g^4 \mathcal{F}$.
  - **Sign & indirect-image reconciliation notes:** (i) Bambi Eq. (5) writes past-directed 4-velocity signs $u_{\mathrm{obs}}^\alpha = (-1, 0, 0, 0)$ and $u_{\mathrm{e}}^t < 0$ (whose minus signs cancel in $g$); we preserve **future-directed** 4-velocities ($u^t > 0$) and future-directed physical photon momenta ($-p_\mu u^\mu > 0$). (ii) Bambi Table 1 omits indirect images formed by rays passing inside $r_{\mathrm{in}}$; our ray tracer continues past empty crossings ($r < r_{\mathrm{in}}$ or $r > r_{\mathrm{out}}$) and therefore retains indirect lensed disk images up to the first opaque material hit.
- **Cosimo Bambi and Enrico Barausse (2011)** — *Astrophysical Journal* **731**, 121 (2011), **`arXiv:1012.2007`** (`paper.tex` verified directly):
  - **Sec. 1 (lines 180–184):** Radiatively efficient thin-disk luminosity regime $L \lesssim 0.3\,L_{\mathrm{Edd}}$.
  - **Sec. 2, Footnote 7 (lines 285–287) & Appendix B, Eqs. (B1)–(B10) (lines 1084–1144):** Explicit confirmation that $\sqrt{-G} = r$ on the Kerr equatorial plane and generic stationary axisymmetric circular-orbit expressions for $\Omega_\pm, \tilde{E}, \tilde{L}_z$. *(Note: we ray-trace per-pixel specific intensity directly and do not use their non-ray-traced Eq. 6 luminosity prefactor noted in their 2015 erratum.)*
- **Li-Xin Li, Erik R. Zimmerman, Ramesh Narayan, and Jeffrey E. McClintock (2005)** — *"Multi-Temperature Blackbody Spectrum of a Thin Accretion Disk around a Kerr Black Hole: Model Computations and Comparison with Observations"* (`KERRBB`), *Astrophysical Journal Supplement* **157**, 335–370 (2005), **`arXiv:astro-ph/0411583v2`** (`ms.tex` verified directly):
  - **Sec. 2, Eq. (8) & Appendix D, Eqs. (D20)–(D38), (D59) (lines 222–262, 2704–2748, 2890):** Zero-torque standard disk total power $\mathcal{L}_{\mathrm{total}} = (1 - \tilde{E}_{\mathrm{in}})\dot{M}c^2 = 4\pi \int_{r_{\mathrm{in}}}^\infty \tilde{E}_{\mathrm{disk}}(r) F_0(r) r\,dr$, isotropic hemispherical relation $I_{\mathrm{bol,out}} = F_{\mathrm{out}} / \pi$ [Eq. (D46)], and Appendix E Eqs. (E1)–(E8) observed intensity transformations.
- **James, von Tunzelmann, Franklin, and Thorne (2015)** (`arXiv:1502.03808v2`, `BHLensRev1.tex`):
  - **Sec. 4.1 (lines 868–1003) & Appendix A.1 Eqs. (A.7), (A.16) (lines 1205, 1324):** Circular equatorial geodesic angular velocity $\Omega = 1 / (a + r^{3/2})$, top-face and bottom-face lensed disk image topology over and under the shadow, and Liouville intensity scaling $I_\nu \propto \nu^3$.

### Source B — Matt Visser (2007 / 2008)

- **Author:** Matt Visser
- **Title:** *The Kerr spacetime: A brief introduction*
- **arXiv Identifier & Verified Version:** `arXiv:0706.0622v3` [gr-qc] (submitted 5 June 2007; v2 revised 30 June 2007; v3 revised 15 January 2008; 41 PDF pages; LaTeX source `Survey-grqc-3.tex`; introductory chapter for *The Kerr Spacetime: Rotating Black Holes in General Relativity*, eds. D. L. Wiltshire, M. Visser, and S. M. Scott, Cambridge University Press, 2009)
- **Verified Sections & Equation Locations:**
  - **Section 1, Eq. (1) (p. 2):** Schwarzschild line element in curvature coordinates with metric signature $(-, +, +, +)$.
  - **Section 5 "Boyer–Lindquist coordinates", Eq. (57) (p. 14):** Expanded Boyer–Lindquist line element (in $G = c = 1$ units with geometric mass $m$ and spin length $a = J / m$):
    $$ds^2 = -\left[1 - \frac{2mr}{r^2 + a^2 \cos^2\theta}\right] dt^2 - \frac{4 m r a \sin^2\theta}{r^2 + a^2 \cos^2\theta}\, dt\, d\phi + \left[\frac{r^2 + a^2 \cos^2\theta}{r^2 - 2mr + a^2}\right] dr^2 + (r^2 + a^2 \cos^2\theta)\, d\theta^2 + \left[r^2 + a^2 + \frac{2 m r a^2 \sin^2\theta}{r^2 + a^2 \cos^2\theta}\right] \sin^2\theta\, d\phi^2.$$
  - **Section 5, Eq. (58) (p. 14):** Large-distance ($r \to \infty$) asymptotic expansion identifying mass $m$ and angular momentum $J = m a$.
  - **Section 5, Eqs. (59)–(62) (p. 15):** Zero-mass ($m \to 0$) limit reducing Boyer–Lindquist coordinates to flat Minkowski spacetime in oblate spheroidal coordinates.
  - **Section 5, Eqs. (68)–(71) (pp. 16–17):** Time-translation Killing vector $K^a = (1, 0, 0, 0)$, azimuthal Killing vector $R^a = (0, 0, 0, 1)$, determinant $\det(g_{ab}) = -\sin^2\theta\, (r^2 + a^2 \cos^2\theta)^2$ [Eq. (70)], and Kretschmann invariant $R_{abcd} R^{abcd}$ [Eq. (71)].
  - **Section 5, Eqs. (72)–(73) (p. 17):** On-axis ($\theta = 0, \pi$) and equatorial ($\theta = \pi/2$) specializations of the line element.
  - **Section 9 "Horizons", Eq. (104) (p. 24):** Horizon coordinate radii $r_\pm \equiv m \pm \sqrt{m^2 - a^2}$ solving $1 - 2m/r + a^2/r^2 = 0$, and non-extremal restriction $a < m$.
  - **Section 10 "Ergospheres", Eqs. (133)–(141) (p. 30) & Section 11, Eq. (157) (p. 36):** Stationary-limit condition $g_{ab} K^a K^b = g_{tt} = 0 \iff r^2 - 2mr + a^2 \cos^2\theta = 0$, stationary-limit radii $r_E^\pm(m, a, \theta) \equiv m \pm \sqrt{m^2 - a^2 \cos^2\theta}$, ordering $r_E^+(m, a, \theta) \ge r_+ \ge r_- \ge r_E^-(m, a, \theta)$ with $r_E^+ = r_+$ only on the rotation axis ($\theta = 0, \pi$), and $g_{tt} > 0$ inside the exterior ergosphere ($r_+ < r < r_E^+$).

---

## 2. Notation Collisions & Source Errata Verified During Review

Careful algebraic comparison of the original TeX sources revealed two symbol collisions across authors and three typographical errors in `arXiv:0706.0622v3` that must not be copied blindly:

1. **Symbol collision for $\Sigma$ and $\rho$:**
   - Standard Boyer–Lindquist notation (and this codebase) defines $\Sigma \equiv r^2 + \chi^2 \cos^2\theta$.
   - James et al. (`arXiv:1502.03808v2`, Eq. A.2) denote $\sqrt{r^2 + a^2 \cos^2\theta}$ by $\rho$ (so $\rho^2 = \Sigma_{\text{impl}}$) and use $\Sigma$ for $\sqrt{(r^2 + a^2)^2 - a^2 \Delta \sin^2\theta}$ (which is $\sqrt{A}$ in MTW and in `docs/mathematical_model.md`). Expanding Eq. (A.1) with Eq. (A.2) reproduces Visser Eq. (57) identically once this mapping is applied.
2. **Symbol collision for $\chi$:**
   - In Visser Section 6, Eq. (75) (p. 18), $\chi \equiv \cos\theta$ is used temporarily as a rational-polynomial polar coordinate.
   - In this codebase (following modern black-hole astrophysics), $\chi \equiv c J / (G M^2)$ denotes **dimensionless black-hole spin**, never $\cos\theta$.
3. **Verified typos in Visser (`arXiv:0706.0622v3`):**
   - **Eq. (74) (p. 17):** In the "alternative" equatorial line element, the last term is printed as $+\frac{2m}{r}(dt + a\,d\phi)^2$, which expands to $+\frac{4ma}{r}\,dt\,d\phi$—contradicting Eq. (73) immediately above it ($-\frac{4ma}{r}\,dt\,d\phi$) and Eq. (63) on p. 15 ($[dt - a \sin^2\theta\,d\phi]^2$). The correct sign inside the square is $(dt - a\,d\phi)^2$.
   - **Eq. (103) (p. 23):** Writes $r^2 + a^2 \sin^2\theta = 0$ followed by *"that is, $r = 0$ and $\theta = \pi/2$"*. At $r = 0, \theta = \pi/2$, $r^2 + a^2 \sin^2\theta = a^2 \ne 0$ for $a \ne 0$. Cross-checking Visser's own Eq. (4) (p. 6) and Eq. (71) (p. 17) confirms the singular metric denominator is $r^2 + a^2 \cos^2\theta = 0$.
   - **Eq. (155) (p. 34):** Drops the outer square root present in Eq. (154) immediately above it when writing $\sqrt{x_E^2 + y_E^2} = \sqrt{r_E(\theta)^2 + a^2}\,\sin\theta$.

---

## 3. Physical & Astronomical Constants Provenance

Unit conversion helpers in `src/beyond_the_event_horizon/kerr.py` distinguish exact SI definitions, empirical laboratory constants, and nominal astronomical conventions:

1. **CODATA 2022 Fundamental Physical Constants** (Mohr, Newell, Taylor, & Tiesinga, *Rev. Mod. Phys.* **97**, 025002, 2025; accessed via `scipy.constants` in SciPy 1.18):
   - **Speed of light in vacuum ($c$):** $299\,792\,458\;\mathrm{m\,s^{-1}}$ — **exact** by the 2019 SI definition of the metre and second.
   - **Newtonian constant of gravitation ($G$):** $6.67430 \times 10^{-11}\;\mathrm{m^3\,kg^{-1}\,s^{-2}}$ with standard uncertainty $\pm 1.5 \times 10^{-15}\;\mathrm{m^3\,kg^{-1}\,s^{-2}}$ (relative standard uncertainty $2.2 \times 10^{-5}$) — **empirical measurement, not exact**. Used when converting SI mass in kilograms ($M_{\mathrm{kg}}$) to $r_g$ and $t_g$.
2. **IAU 2015 Resolution B3 Nominal Solar Conversion Constants** (Prša et al., *Astronomical Journal* **152**, 41, 2016; `arXiv:1605.09788`):
   - **Nominal solar mass parameter ($(GM)_\odot^{\mathrm{N}}$):** $1.327\,124\,4 \times 10^{20}\;\mathrm{m^3\,s^{-2}}$ — **adopted nominal convention** recommended by the International Astronomical Union for expressing mass in nominal solar masses ($M / M_\odot^{\mathrm{N}}$). Because heliocentric astrometry determines the product $G M_\odot$ orders of magnitude more precisely than laboratory $G$, computing $G M = (M / M_\odot^{\mathrm{N}})\,(GM)_\odot^{\mathrm{N}}$ avoids introducing the $2.2 \times 10^{-5}$ laboratory-$G$ uncertainty into solar-mass gravitational scales while remaining an adopted 8-significant-digit convention rather than an exact physical law.
