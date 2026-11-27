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

## 3. Idealized Thin-Disk Emission Model & Omitted Physics

- **Implemented idealized thin-disk assumptions (`disk.py`, `transfer.py`):**
  - Stationary, axisymmetric, equatorial ($\theta = \pi/2$), geometrically razor-thin, optically thick (opaque) Novikov–Thorne / Page–Thorne disk with circular geodesic orbital motion outside $r_{\mathrm{in}} \ge r_{\mathrm{ISCO}}(\chi, s)$, zero viscous torque at $r_{\mathrm{in}}$, locally isotropic blackbody surface emission ($\Upsilon = 1$), and initial spectral hardening factor $f_{\mathrm{col}} = 1.0$.
  - **Proposed diagnostic parameters (not observational measurements):** $M = 10^8\,M_\odot$, $\chi = +0.9$, prograde $+\phi$ orbit ($s = +1$, $r_{\mathrm{in}} = r_{\mathrm{ISCO}} \approx 2.32088\,r_g$), bounded diagnostic outer radius $r_{\mathrm{out}} = 30\,r_g$, and $\dot{M} = 0.1\,M_\odot\,\mathrm{yr}^{-1}$.
  - **Unit conversions & thin-disk scale consistency:** Converting $\dot{M}$ uses $M_\odot = (GM)_\odot^{\mathrm{N}} / G_{\mathrm{CODATA2022}} \approx 1.98841 \times 10^{30}\;\mathrm{kg}$ and the exact IAU Julian year $365.25 \times 86\,400 = 31\,557\,600\;\mathrm{s}$ ($\dot{M} \approx 6.3009 \times 10^{21}\;\mathrm{kg\,s^{-1}}$). With radiative efficiency $\eta = 1 - \tilde{E}_{\mathrm{ISCO}} \approx 0.15575$, the infinite-disk luminosity $L_{\mathrm{disk}} = \eta \dot{M} c^2 \approx 8.82 \times 10^{37}\;\mathrm{W}$ corresponds to an Eddington ratio $L_{\mathrm{disk}} / L_{\mathrm{Edd}} \approx 0.070$ (within the nominal $0.01 \lesssim L / L_{\mathrm{Edd}} \lesssim 0.30$ radiatively efficient thin-disk window; this checks scale consistency only and does **not** prove the idealized zero-torque razor-thin approximation exact).
  - **Outer-radius truncation (`30 r_g`):** Truncating the diagnostic disk at $r_{\mathrm{out}} = 30\,r_g$ captures $\approx 77.2\%$ of the infinite-disk bolometric power ($T_{\mathrm{eff}}(30\,r_g) \approx 3.32 \times 10^4\;\mathrm{K}$ vs. peak $1.12 \times 10^5\;\mathrm{K}$ at $r \approx 3.44\,r_g$). It is a bounded ray-tracing truncation choice, **not** a physical outer AGN disk edge and **not** a converged full optical/IR spectrum.
- **Explicitly omitted astrophysical processes:**
  - Finite vertical disk thickness ($H/r > 0$) and vertical pressure structure.
  - Magnetorotational turbulence, time-dependent GRMHD variability, and spiral shocks (no animated procedural noise is added to fake plasma).
  - Hot X-ray corona, Compton scattering, and non-isotropic limb darkening ($\Upsilon \ne 1$).
  - Returning radiation / disk self-irradiation (photons emitted by the disk, bent back onto the disk, and reprocessed).
  - Emission inside the plunging region ($r_+ < r < r_{\mathrm{ISCO}}$) and nonzero inner-edge magnetic torque.

---

## 4. Camera Trajectory, Transfer-Map Reuse Limits, and Diagnostic Scope

- **Diagnostic ZAMO cameras only:** Only instantaneous ZAMO/FIDO pinhole cameras are implemented: the preserved `10°` VFOV shadow camera and a separate `24°` VFOV first-light camera at $r_{\mathrm{O}} = 100\,r_g, \theta_{\mathrm{O}} = 60^\circ$ (which frames the full $r_{\mathrm{out}} = 30\,r_g$ disk and its lensed arches without cropping). Moving-camera Lorentz boosts, geodesic camera orbits, and ray-bundle anti-aliasing are not implemented yet.
- **Geometry transfer-map cache boundaries:** Saved `DiskTransferMap` caches decouple ray-tracing geometry from disk emission ($M$, $\dot{M}$, $f_{\mathrm{col}}$) and display exposure/gamma. Cache reuse is valid **only** when $\chi$, observer position/velocity, camera orientation/FOV/resolution, solver tolerances, and geometric disk bounds $(r_{\mathrm{in}}, r_{\mathrm{out}})$ are unchanged. These conditions are enforced: every map records a SHA-256 fingerprint of the geometry-determining source files (`batch.py`, `geodesics.py`, `kerr.py`, `observer.py`, `transfer.py`; line endings normalized) plus the schema version and camera/sampling conventions, and loading or evaluating a map produced by different code, schema, or conventions is refused. Camera position/view/resolution and every solver tolerance and integration limit are compared whenever the intended `camera` and `solver_cfg` are passed (the first-light and benchmark scripts always pass them). The fingerprint is deliberately conservative: any edit to those files, including display-only code in `transfer.py`, invalidates saved maps. Reusing a fixed-view transfer map for a steady axisymmetric disk cannot produce camera motion or physical time evolution (writing repeated frames from one static map would not represent a dynamic simulation).
- **Low-resolution diagnostic imagery:** At `32 × 18` or `64 × 36`, pixel-center pinhole sampling resolves the primary direct disk crescent, Doppler beaming asymmetry, central inner-ISCO dark depression, and primary lensed underside/top arch, while exponentially narrow higher-order photon rings remain sub-pixel and unresolved. False-color $g$-maps represent diagnostic frequency-shift ratios, **not** visible-light color photographs.

---

- **Optimized tracers & their trust status:** The scalar `trace_ray_with_thin_disk` (SciPy `DOP853`) remains the trusted reference. `compute_disk_transfer_map(..., workers=N)` runs that identical code in `N` CPU processes (bit-identical results, tested). The batched engine (`batch.py`) is a separate implementation (same equations, SciPy `DOP853` tableau and step controller, same thresholds) whose agreement with the reference is measured per image and tested; it can miss two equatorial crossings falling inside one accepted step (the reference scans 8 dense-output sub-nodes per step) and stops at the first disk hit. Its agreement is demonstrated only for the tested scenes and tolerances, not universally.
- **Sampling estimates:** A `k`-times supersampled pixel is the mean of `k x k` stratified sub-pixel rays (box filter); convergence is measured against a finite higher-sampling estimate (e.g. `8 x 8` sub-rays), which is itself not exact. Adaptive refinement flags pixels whose 3x3 neighbourhood mixes ray outcomes or exceeds a radiance-contrast threshold; smooth pixels keep one ray, so their residual error is not reduced. No rings or details are painted, interpolated, or AI-generated.

## 5. Artistic Display & Playback-Time Distinction

- **Artistic & display pipeline not implemented yet:** Spectral-to-RGB color conversion, HDR exposure/tone mapping, anti-aliasing/spatial filtering, motion blur, camera lens flare, and FFmpeg/Remotion video composition are not implemented in this milestone.
- **Playback duration vs. physical simulation time:** The configured `duration_seconds = 30` at `fps = 24` (`720` frames) specifies the **intended video playback duration** only. The mapping between video frame time and physical black-hole coordinate/observer proper time (recall $t_g = G M / c^3 \approx 492.55\;\mathrm{s} \approx 8.21\;\mathrm{min}$ for $M = 10^8\,M_\odot$), as well as any camera orbital motion, must be defined explicitly in a later milestone.
