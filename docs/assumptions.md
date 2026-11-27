# Physical Assumptions, Scope Boundaries, and Model Limitations

This document separates what the current Kerr geometry module models from physical, numerical, observational, and artistic components that are **not** yet implemented.

---

## 1. Chosen Spacetime Assumptions

- **Stationary, axisymmetric, vacuum, uncharged Kerr spacetime:** The black hole is modeled as an isolated, time-independent, electrically neutral ($Q_{\mathrm{elec}} = 0$), asymptotically flat solution of the vacuum Einstein equations ($R_{\mu\nu} = 0$) with zero cosmological constant ($\Lambda = 0$).
- **Neglected gravitational effects:** Accretion-disk self-gravity, companion stars, gravitational radiation, time-dependent mass/spin evolution, and surrounding dark-matter or stellar-cluster potentials are ignored.
- **Non-extremal spin restriction:** Only $|\chi| < 1$ is supported in code (`config/simulation_proposed.json` proposes $\chi = +0.9$, $M = 10^8\,M_\odot$, inclination $60^\circ$ strictly as **proposed simulation parameters**, not measurements of a real astrophysical source).

---

## 2. Coordinate & Floating-Point Limitations

- **Boyer–Lindquist horizon coordinate breakdown:** Boyer–Lindquist coordinates $(t, r, \theta, \phi)$ become singular at the outer event horizon $r_+ = 1 + \sqrt{1 - \chi^2}$ ($\Delta \to 0^+$). Rays or cameras plunging across $r = r_+$ cannot be integrated smoothly in Boyer–Lindquist coordinates without transforming to horizon-penetrating coordinates (e.g., ingoing Kerr / Kerr–Schild / Doran coordinates).
- **Polar-axis coordinate degeneracy:** At $\theta = 0$ and $\theta = \pi$, $\sin\theta = 0$ renders the $4 \times 4$ coordinate matrix $g_{\mu\nu}$ singular ($\det g = 0$) and $g^{\phi\phi}$ undefined. No artificial $\epsilon$-clamping is applied to hide singular denominators.
- **IEEE-754 `float64` conditioning:** While `float64` achieves $\sim 10^{-16}$ relative precision at well-conditioned exterior points ($r \gtrsim 2$, $\theta$ bounded away from $0$ and $\pi$), the matrix condition number grows without bound as $r \to r_+^+$ ($\propto \Delta^{-1}$) or $\theta \to 0^+, \pi^-$ ($\propto \sin^{-2}\theta$). Numerical accuracy degrades predictably near these coordinate singularities.
- **Horizon coordinate radius $\ne$ apparent shadow size:** The normalized horizon coordinate radius ($r_+ / r_g \approx 1.4359$ at $\chi = 0.9$) is a Boyer–Lindquist coordinate value, **not** the apparent angular or impact-parameter radius of the black-hole shadow on an observer's sky (which is governed by unstable spherical photon orbits and critical curves, e.g., $3\sqrt{3}\,r_g \approx 5.196\,r_g$ for Schwarzschild).

---

## 3. Accretion-Flow & Emission Models Not Implemented Yet

- No thin accretion disk (e.g., Novikov–Thorne), geometrically thick torus, corona, jet, or volumetric GRMHD plasma model exists yet.
- No radiative transfer, optical depth / absorption, thermal or synchrotron emissivity, gravitational redshift, or relativistic Doppler beaming ($I_\nu / \nu^3 = \text{const.}$) is implemented yet.

---

## 4. Camera, Observer, and Ray-Tracing Models Not Implemented Yet

- No fiducial observer (FIDO) orthonormal tetrad, moving-camera Lorentz boost / relativistic aberration, local-sky pixel mapping, null geodesic ODE integrator, or ray-bundle (geodesic-deviation) solver is implemented in this milestone.
- **Scope of current tests:** Passing the unit and numerical tests in `tests/` verifies configuration validation, unit-scale conversions, horizon/ergosurface formulas, and algebraic/numerical properties of $g_{\mu\nu}$ and $g^{\mu\nu}$ on the exterior Boyer–Lindquist domain. **They do not validate photon trajectories, shadow shapes, frequency shifts, disk colors, or rendered images.**

---

## 5. Artistic Display & Playback-Time Distinction

- **Artistic & display pipeline not implemented yet:** Spectral-to-RGB color conversion, HDR exposure/tone mapping, anti-aliasing/spatial filtering, motion blur, camera lens flare, and FFmpeg/Remotion video composition are not implemented in this milestone.
- **Playback duration vs. physical simulation time:** The configured `duration_seconds = 30` at `fps = 24` (`720` frames) specifies the **intended video playback duration** only. The mapping between video frame time and physical black-hole coordinate/observer proper time (recall $t_g = G M / c^3 \approx 492.55\;\mathrm{s} \approx 8.21\;\mathrm{min}$ for $M = 10^8\,M_\odot$), as well as any camera orbital motion, must be defined explicitly in a later milestone.
