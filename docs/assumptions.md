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
- **IEEE-754 `float64` conditioning & epsilon terminology:** In IEEE-754 binary64, `np.finfo(np.float64).eps` is $2^{-52} \approx 2.22 \times 10^{-16}$, whereas the round-to-nearest unit roundoff is $u = 2^{-53} \approx 1.11 \times 10^{-16}$ (`np.finfo(np.float64).epsneg`). While `float64` achieves $\sim 10^{-16}$ relative precision at well-conditioned exterior points ($r \gtrsim 2$, $\theta$ bounded away from $0$ and $\pi$), the matrix condition number grows without bound as $r \to r_+^+$ ($\propto \Delta^{-1}$) or $\theta \to 0^+, \pi^-$ ($\propto \sin^{-2}\theta$). Numerical accuracy degrades predictably near these coordinate singularities.
- **Finite termination boundaries in ray tracing:**
  - *Near-horizon capture buffer:* Backward ray integration stops outside the outer horizon at $r_{\mathrm{cap}} = r_+(\chi) + \delta_r$ ($\delta_r > 0$, default $10^{-2}\,r_g$). This is a documented **numerical capture approximation** in Boyer–Lindquist coordinates, not integration across the event horizon.
  - *Finite background sphere:* Escaping rays terminate upon crossing $r_{\mathrm{bg}} > r_{\mathrm{O}}$ (default $1000\,r_g$) outward in the backward-tracing direction. This finite sphere is **not** spatial infinity ($r = \infty$) and introduces a small, measurable $O(r_{\mathrm{bg}}^{-1})$ parallax/deflection truncation when compared with asymptotic formulas.
  - *Polar-axis guard buffer:* Rays approaching within $\delta_\theta$ (default $10^{-5}\;\mathrm{rad}$) of $\theta = 0$ or $\theta = \pi$ terminate explicitly as `unsupported_coordinate_boundary` rather than clamping $\sin\theta$ or misclassifying the ray as captured.
- **Horizon coordinate radius $\ne$ apparent shadow size:** The normalized horizon coordinate radius ($r_+ / r_g \approx 1.4359$ at $\chi = 0.9$) is a Boyer–Lindquist coordinate value, **not** the apparent angular or impact-parameter radius of the black-hole shadow on an observer's sky (which is governed by unstable spherical photon orbits and critical curves, e.g., $3\sqrt{3}\,r_g \approx 5.196\,r_g$ for Schwarzschild).

---

## 3. Accretion-Flow & Emission Models Not Implemented Yet

- No thin accretion disk (e.g., Novikov–Thorne), geometrically thick torus, corona, jet, or volumetric GRMHD plasma model exists yet.
- No radiative transfer, optical depth / absorption, thermal or synchrotron emissivity, gravitational redshift, or relativistic Doppler beaming ($I_\nu / \nu^3 = \text{const.}$) is implemented yet.

---

## 4. Camera Trajectory, Ray Bundles, and Shadow-Diagnostic Scope

- **Diagnostic ZAMO camera only:** Only an instantaneous ZAMO/FIDO orthonormal frame and pinhole diagnostic camera (proposed diagnostic view at $r_{\mathrm{O}} = 100\,r_g$, $\theta_{\mathrm{O}} = 60^\circ$, $\phi_{\mathrm{O}} = 0$, $\mathrm{VFOV} = 10^\circ$) are implemented. Moving-camera Lorentz boosts (relativistic aberration relative to ZAMO), geodesic camera orbits, and ray-bundle (geodesic-deviation) anti-aliasing are not implemented yet.
- **Scope of current tests & diagnostic shadow image:** Passing the metric, observer, and geodesic tests—and generating a low-resolution diagnostic shadow classification map—validates exterior Kerr geometry, local ZAMO photon initialization, conservation of $H$ and $Q$, Schwarzschild shadow angular size, and Kerr radial turning-point classifications. **A binary/categorical shadow-classification diagnostic does NOT validate accretion-disk emission, relativistic color/brightness shifts, radiative transfer, or photorealistic rendering.**

---

## 5. Artistic Display & Playback-Time Distinction

- **Artistic & display pipeline not implemented yet:** Spectral-to-RGB color conversion, HDR exposure/tone mapping, anti-aliasing/spatial filtering, motion blur, camera lens flare, and FFmpeg/Remotion video composition are not implemented in this milestone.
- **Playback duration vs. physical simulation time:** The configured `duration_seconds = 30` at `fps = 24` (`720` frames) specifies the **intended video playback duration** only. The mapping between video frame time and physical black-hole coordinate/observer proper time (recall $t_g = G M / c^3 \approx 492.55\;\mathrm{s} \approx 8.21\;\mathrm{min}$ for $M = 10^8\,M_\odot$), as well as any camera orbital motion, must be defined explicitly in a later milestone.
