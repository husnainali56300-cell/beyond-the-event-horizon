"""Equatorial thin-disk ray intersections, reusable geometry transfer maps, and display mapping.

Separates rendering into three strictly decoupled stages:
1. Geometry & equatorial disk intersection ray tracing (``compute_disk_transfer_map``),
   producing a validated, reusable ``DiskTransferMap`` cache.
2. Relativistic disk emission and frequency-shift evaluation
   (``evaluate_disk_emission_on_transfer_map``), which reuses ``DiskTransferMap``
   whenever spacetime spin, camera/observer state, and disk geometric boundaries
   ``(r_in_rg, r_out_rg)`` match.
3. Global display tone mapping and diagnostic false-color visualization
   (``render_grayscale_brightness_rgb``, ``render_frequency_shift_diagnostic_rgb``),
   which operate on linear radiance / ``g`` arrays without retracing rays.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from enum import Enum
import hashlib
import json
import math
from pathlib import Path
import struct
import time
from typing import Any
import zlib

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from beyond_the_event_horizon.disk import (
    ThinDiskModel,
    observed_bolometric_intensity,
    photon_frequency_shift,
)
from beyond_the_event_horizon.geodesics import (
    ConservedQuantities,
    GeodesicSolverConfig,
    _hamiltonian_and_scale,
    _inverse_and_partials_scalar,
    _RhsBudgetExceeded,
    photon_conserved_quantities,
    scaled_carter_drift,
)
from beyond_the_event_horizon.kerr import (
    outer_horizon_radius,
    validate_exterior_coordinates,
    validate_spin,
)
from beyond_the_event_horizon.observer import (
    InitialPhoton,
    PinholeCamera,
    ZAMOFrame,
    initialize_camera_photon,
)

TRANSFER_MAP_SCHEMA_VERSION: str = "beyond_the_event_horizon.disk_transfer_map.v2"
FIRST_LIGHT_DEFAULT_VFOV_DEG: float = 24.0

# Modules whose source determines traced geometry. Any edit to them changes the fingerprint
# and invalidates saved caches (conservative: display-only edits in transfer.py also invalidate).
_GEOMETRY_SOURCE_MODULES: tuple[str, ...] = ("batch", "geodesics", "kerr", "observer", "transfer")

TRANSFER_MAP_CONVENTIONS: dict[str, Any] = {
    "coordinates": "Boyer-Lindquist (t, r, theta, phi)",
    "metric_signature": "(-, +, +, +)",
    "tracing_direction": "backward_decreasing_affine_parameter",
    "photon_local_energy_normalization": 1.0,
    "camera_axes": {
        "optical_axis": "-e_(r_hat)",
        "screen_up": "-e_(theta_hat)",
        "screen_right": "+e_(phi_hat)",
    },
    "sampling_pattern": "pinhole_pixel_centers_top_left_origin",
}


def geometry_code_fingerprint() -> str:
    """Return SHA-256 over the geometry-determining package sources (line endings normalized)."""
    pkg_dir = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for name in _GEOMETRY_SOURCE_MODULES:
        digest.update(name.encode("utf-8") + b"\0")
        digest.update((pkg_dir / f"{name}.py").read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


class DiskRayStatus(str, Enum):
    """Distinct outcomes for backward ray tracing in the presence of an opaque thin disk."""

    DISK_HIT = "disk_hit"
    CAPTURED_NEAR_HORIZON = "captured_near_horizon"
    ESCAPED_BACKGROUND = "escaped_background"
    UNSUPPORTED_COORDINATE_BOUNDARY = "unsupported_coordinate_boundary"
    BUDGET_EXHAUSTED = "budget_exhausted"
    INTEGRATION_FAILURE = "integration_failure"
    UNCOMPUTED = "uncomputed"


DISK_STATUS_TO_CODE: dict[DiskRayStatus, int] = {
    DiskRayStatus.UNCOMPUTED: 0,
    DiskRayStatus.DISK_HIT: 1,
    DiskRayStatus.CAPTURED_NEAR_HORIZON: 2,
    DiskRayStatus.ESCAPED_BACKGROUND: 3,
    DiskRayStatus.UNSUPPORTED_COORDINATE_BOUNDARY: 4,
    DiskRayStatus.BUDGET_EXHAUSTED: 5,
    DiskRayStatus.INTEGRATION_FAILURE: 6,
}
CODE_TO_DISK_STATUS: dict[int, DiskRayStatus] = {v: k for k, v in DISK_STATUS_TO_CODE.items()}

# Non-grayscale diagnostic RGB markings so failures/timeouts NEVER masquerade as black space.
NON_VALID_DIAGNOSTIC_RGB: dict[DiskRayStatus, tuple[int, int, int]] = {
    DiskRayStatus.UNSUPPORTED_COORDINATE_BOUNDARY: (0, 200, 220),  # Cyan
    DiskRayStatus.BUDGET_EXHAUSTED: (255, 190, 0),  # Amber
    DiskRayStatus.INTEGRATION_FAILURE: (230, 30, 50),  # Red
    DiskRayStatus.UNCOMPUTED: (180, 0, 200),  # Magenta
}


def make_first_light_camera(
    *,
    width: int = 32,
    height: int = 18,
    r_observer: float = 100.0,
    inclination_deg: float = 60.0,
    phi_observer: float = 0.0,
    t_observer: float = 0.0,
    vfov_deg: float = FIRST_LIGHT_DEFAULT_VFOV_DEG,
) -> PinholeCamera:
    """Create the first-light diagnostic camera without altering the shadow camera default.

    At ``r_observer = 100 r_g`` and ``inclination_deg = 60``, ``vfov_deg = 24`` (``HFOV ~ 41.4 deg``
    for 16:9 square pixels) subtends ``+-37.8 r_g`` horizontally and ``+-21.3 r_g`` vertically at
    the black-hole plane, framing the entire ``r_out = 30 r_g`` thin disk (including its lensed
    top and bottom arches) without cropping the outer edge.
    """
    return PinholeCamera(
        r_observer=r_observer,
        inclination_deg=inclination_deg,
        phi_observer=phi_observer,
        t_observer=t_observer,
        vfov_deg=vfov_deg,
        width=width,
        height=height,
    )


@dataclass(frozen=True)
class EquatorialCrossing:
    """Localized crossing of the equatorial plane ``theta = pi / 2`` along a backward ray."""

    affine_parameter: float
    emission_time: float
    radius: float
    phi_raw: float
    phi_wrapped: float
    momentum_covariant: np.ndarray
    backward_theta_crossing: str
    surface_side: str
    surface_side_code: int
    is_grazing: bool


@dataclass(frozen=True)
class DiskRayResult:
    """Outcome, opaque disk intersection (if any), and invariants for a single traced ray."""

    status: DiskRayStatus
    reason: str
    hit: EquatorialCrossing | None
    prior_equatorial_crossings: int
    final_affine_parameter: float
    final_state: np.ndarray
    rhs_evaluations: int
    initial_invariants: ConservedQuantities
    sampled_max_abs_hamiltonian_error: float
    sampled_max_normalized_hamiltonian_error: float
    sampled_max_scaled_carter_error: float
    turning_point_radius: float | None = None


def trace_ray_with_thin_disk(
    photon: InitialPhoton,
    chi: float,
    r_in_rg: float,
    r_out_rg: float,
    config: GeodesicSolverConfig | None = None,
    *,
    coplanar_buffer_rad: float = 1e-8,
    grazing_ptheta_tol: float = 1e-12,
    substep_samples: int = 8,
) -> DiskRayResult:
    """Trace a backward ray and locate the first opaque equatorial thin-disk intersection.

    Key numerical & physical properties:
    - Uses ``DOP853`` with ``dense_output=True`` and scans every accepted step across
      ``substep_samples`` internal nodes of the 7th-order dense interpolant, refining
      every sign change of ``theta(lambda) - pi/2`` via ``scipy.optimize.brentq``
      (``xtol=1e-13``) without zero-length ODE restarts.
    - Empty crossings through the inner hole (``r < r_in_rg``) or beyond ``r > r_out_rg``
      increment ``prior_equatorial_crossings`` and continue tracing, naturally capturing
      indirect (higher-order lensed) disk images.
    - Stops at the FIRST material hit ``r_in_rg <= r <= r_out_rg`` along the backward ray
      from the camera (opaque foreground surface occludes anything behind it), and
      computes invariant errors strictly over the physical path ``[0, lambda_hit]``.
    - Never masks foreground disk hits with the vacuum capture shadow.
    """
    spin = validate_spin(chi)
    cfg = config if config is not None else GeodesicSolverConfig()
    if r_in_rg <= outer_horizon_radius(spin) or r_out_rg <= r_in_rg:
        raise ValueError(
            f"Disk radii must satisfy r_+(chi) < r_in_rg < r_out_rg, got ({r_in_rg!r}, {r_out_rg!r})."
        )
    if substep_samples < 2:
        raise ValueError("substep_samples must be >= 2.")

    y0 = photon.state_vector
    _, r0, theta0, _, _ = validate_exterior_coordinates(
        y0[1], y0[2], spin, t=y0[0], phi=y0[3]
    )
    r_plus = outer_horizon_radius(spin)
    r_capture = r_plus + cfg.horizon_buffer
    r_bg = cfg.background_radius
    if r0 <= r_capture:
        raise ValueError(f"Observer radius r={r0!r} must exceed r_capture={r_capture:.12g}.")
    if r0 >= r_bg:
        raise ValueError(f"background_radius={r_bg!r} must exceed observer radius r={r0!r}.")
    if not (cfg.axis_buffer < theta0 < math.pi - cfg.axis_buffer):
        raise ValueError(f"Observer theta={theta0!r} lies inside axis_buffer={cfg.axis_buffer!r}.")

    init_inv = photon_conserved_quantities(r0, theta0, y0[4:], spin)
    half_pi = 0.5 * math.pi

    if abs(theta0 - half_pi) <= coplanar_buffer_rad:
        h0, s0 = _hamiltonian_and_scale(r0, theta0, y0[4:], spin)
        return DiskRayResult(
            status=DiskRayStatus.UNSUPPORTED_COORDINATE_BOUNDARY,
            reason=(
                f"Coplanar observer |theta - pi/2|={abs(theta0 - half_pi):.3e} <= "
                f"coplanar_buffer_rad={coplanar_buffer_rad:.3e} is unsupported for razor-thin disk."
            ),
            hit=None,
            prior_equatorial_crossings=0,
            final_affine_parameter=0.0,
            final_state=y0.copy(),
            rhs_evaluations=0,
            initial_invariants=init_inv,
            sampled_max_abs_hamiltonian_error=abs(h0),
            sampled_max_normalized_hamiltonian_error=abs(h0) / s0,
            sampled_max_scaled_carter_error=0.0,
        )

    atol_vec = cfg.resolved_atol()
    rhs_calls = 0

    def _safe_rhs(_lam: float, y: np.ndarray) -> np.ndarray:
        nonlocal rhs_calls
        rhs_calls += 1
        if rhs_calls > cfg.max_rhs_evaluations:
            raise _RhsBudgetExceeded(
                f"Exceeded max_rhs_evaluations={cfg.max_rhs_evaluations}."
            )

        r_cur = float(y[1])
        th_cur = float(y[2])
        if not (math.isfinite(r_cur) and math.isfinite(th_cur)):
            return np.full(8, np.nan, dtype=np.float64)
        if r_cur <= r_plus or th_cur <= 0.0 or th_cur >= math.pi:
            return np.full(8, np.nan, dtype=np.float64)
        delta_cur = r_cur * r_cur - 2.0 * r_cur + spin * spin
        sin_cur = math.sin(th_cur)
        if delta_cur <= 0.0 or sin_cur <= 0.0:
            return np.full(8, np.nan, dtype=np.float64)

        p_t, p_r, p_th, p_ph = float(y[4]), float(y[5]), float(y[6]), float(y[7])
        g_vals, dr_vals, dth_vals = _inverse_and_partials_scalar(r_cur, th_cur, spin)
        g_tt, g_tphi, g_rr, g_thth, g_phph = g_vals
        dg_tt_dr, dg_tphi_dr, dg_rr_dr, dg_thth_dr, dg_phph_dr = dr_vals
        dg_tt_dth, dg_tphi_dth, dg_rr_dth, dg_thth_dth, dg_phph_dth = dth_vals

        dt = g_tt * p_t + g_tphi * p_ph
        dr = g_rr * p_r
        dth = g_thth * p_th
        dph = g_tphi * p_t + g_phph * p_ph

        pt2 = p_t * p_t
        two_pt_pph = 2.0 * p_t * p_ph
        pr2 = p_r * p_r
        pth2 = p_th * p_th
        pph2 = p_ph * p_ph

        dpr = -0.5 * (
            dg_tt_dr * pt2
            + dg_tphi_dr * two_pt_pph
            + dg_rr_dr * pr2
            + dg_thth_dr * pth2
            + dg_phph_dr * pph2
        )
        dpth = -0.5 * (
            dg_tt_dth * pt2
            + dg_tphi_dth * two_pt_pph
            + dg_rr_dth * pr2
            + dg_thth_dth * pth2
            + dg_phph_dth * pph2
        )
        return np.array([dt, dr, dth, dph, 0.0, dpr, dpth, 0.0], dtype=np.float64)

    def _horizon_event(_lam: float, y: np.ndarray) -> float:
        return float(y[1]) - r_capture

    _horizon_event.terminal = True  # type: ignore[attr-defined]
    _horizon_event.direction = -1.0  # type: ignore[attr-defined]

    def _background_event(_lam: float, y: np.ndarray) -> float:
        return float(y[1]) - r_bg

    _background_event.terminal = True  # type: ignore[attr-defined]
    _background_event.direction = 1.0  # type: ignore[attr-defined]

    def _axis_event(_lam: float, y: np.ndarray) -> float:
        th = float(y[2])
        return min(th - cfg.axis_buffer, (math.pi - cfg.axis_buffer) - th)

    _axis_event.terminal = True  # type: ignore[attr-defined]
    _axis_event.direction = -1.0  # type: ignore[attr-defined]

    def _radial_turning_event(_lam: float, y: np.ndarray) -> float:
        return float(y[5])

    _radial_turning_event.terminal = False  # type: ignore[attr-defined]
    _radial_turning_event.direction = -1.0  # type: ignore[attr-defined]

    try:
        sol = solve_ivp(
            _safe_rhs,
            t_span=(0.0, -cfg.max_affine_span),
            y0=y0,
            method="DOP853",
            rtol=cfg.rtol,
            atol=atol_vec,
            max_step=cfg.max_step,
            dense_output=True,
            events=[_horizon_event, _background_event, _axis_event, _radial_turning_event],
        )
    except _RhsBudgetExceeded as exc:
        h0, s0 = _hamiltonian_and_scale(r0, theta0, y0[4:], spin)
        return DiskRayResult(
            status=DiskRayStatus.BUDGET_EXHAUSTED,
            reason=str(exc),
            hit=None,
            prior_equatorial_crossings=0,
            final_affine_parameter=0.0,
            final_state=y0.copy(),
            rhs_evaluations=rhs_calls,
            initial_invariants=init_inv,
            sampled_max_abs_hamiltonian_error=abs(h0),
            sampled_max_normalized_hamiltonian_error=abs(h0) / s0,
            sampled_max_scaled_carter_error=0.0,
        )
    except Exception as exc:  # pragma: no cover - defensive guard
        h0, s0 = _hamiltonian_and_scale(r0, theta0, y0[4:], spin)
        return DiskRayResult(
            status=DiskRayStatus.INTEGRATION_FAILURE,
            reason=f"Unhandled solver exception: {type(exc).__name__}: {exc}",
            hit=None,
            prior_equatorial_crossings=0,
            final_affine_parameter=0.0,
            final_state=y0.copy(),
            rhs_evaluations=rhs_calls,
            initial_invariants=init_inv,
            sampled_max_abs_hamiltonian_error=abs(h0),
            sampled_max_normalized_hamiltonian_error=abs(h0) / s0,
            sampled_max_scaled_carter_error=0.0,
        )

    t_hist = sol.t
    y_hist = sol.y
    dense = sol.sol

    # Scan accepted steps in causal backward order (lam: 0 -> negative) for equatorial crossings
    prior_crossings = 0
    found_hit: EquatorialCrossing | None = None
    hit_step_limit = y_hist.shape[1] - 1
    dedup_lam_tol = 1e-11

    if dense is not None and len(t_hist) >= 2:
        last_crossing_lam: float | None = None
        for step_idx in range(len(t_hist) - 1):
            lam_a = float(t_hist[step_idx])
            lam_b = float(t_hist[step_idx + 1])
            if lam_a == lam_b:
                continue

            sub_lams = np.linspace(lam_a, lam_b, substep_samples + 1, dtype=np.float64)
            sub_states = dense(sub_lams)
            th_offsets = sub_states[2, :] - half_pi

            for sub_i in range(substep_samples):
                fa = float(th_offsets[sub_i])
                fb = float(th_offsets[sub_i + 1])
                la = float(sub_lams[sub_i])
                lb = float(sub_lams[sub_i + 1])

                root_lam: float | None = None
                if fa == 0.0:
                    root_lam = la
                elif fb == 0.0:
                    root_lam = lb
                elif (fa < 0.0 < fb) or (fb < 0.0 < fa):
                    root_lam = float(
                        brentq(
                            lambda l_val: float(dense(l_val)[2]) - half_pi,
                            la,
                            lb,
                            xtol=1e-13,
                            rtol=4.0 * float(np.finfo(np.float64).eps),
                            maxiter=100,
                        )
                    )

                if root_lam is None:
                    continue
                if last_crossing_lam is not None and abs(root_lam - last_crossing_lam) <= dedup_lam_tol:
                    continue
                last_crossing_lam = root_lam

                y_cross = np.asarray(dense(root_lam), dtype=np.float64)
                # Preserve exact Killing invariants p_t and p_phi from initial state
                p_cov_cross = np.array(
                    [float(y0[4]), float(y_cross[5]), float(y_cross[6]), float(y0[7])],
                    dtype=np.float64,
                )
                r_cross = float(y_cross[1])
                p_th_cross = float(p_cov_cross[2])
                is_grazing = abs(p_th_cross) <= grazing_ptheta_tol

                # Determine surface side approached by the backward ray:
                # For backward tracing (dlambda < 0), dtheta/d(-lambda) = -g^{thth} p_theta.
                # - Approaching pi/2 from northern hemisphere (theta < pi/2 -> pi/2) has
                #   dtheta/d(-lambda) > 0 <=> p_theta < 0 => hits top (+z, north) disk face.
                # - Approaching pi/2 from southern hemisphere (theta > pi/2 -> pi/2) has
                #   dtheta/d(-lambda) < 0 <=> p_theta > 0 => hits bottom (-z, south) disk face.
                if is_grazing:
                    surface_side = "grazing"
                    surface_code = 0
                    crossing_dir = "grazing"
                elif p_th_cross < 0.0 or (p_th_cross == 0.0 and fa < 0.0):
                    surface_side = "north_top"
                    surface_code = 1
                    crossing_dir = "north_to_south"
                else:
                    surface_side = "south_bottom"
                    surface_code = -1
                    crossing_dir = "south_to_north"

                if r_in_rg <= r_cross <= r_out_rg:
                    if is_grazing:
                        found_hit = EquatorialCrossing(
                            affine_parameter=root_lam,
                            emission_time=float(y_cross[0]),
                            radius=r_cross,
                            phi_raw=float(y_cross[3]),
                            phi_wrapped=float(math.fmod(float(y_cross[3]), 2.0 * math.pi) % (2.0 * math.pi)),
                            momentum_covariant=p_cov_cross,
                            backward_theta_crossing=crossing_dir,
                            surface_side=surface_side,
                            surface_side_code=surface_code,
                            is_grazing=True,
                        )
                        hit_step_limit = step_idx
                        break

                    phi_raw = float(y_cross[3])
                    phi_wrap = phi_raw % (2.0 * math.pi)
                    found_hit = EquatorialCrossing(
                        affine_parameter=root_lam,
                        emission_time=float(y_cross[0]),
                        radius=r_cross,
                        phi_raw=phi_raw,
                        phi_wrapped=phi_wrap,
                        momentum_covariant=p_cov_cross,
                        backward_theta_crossing=crossing_dir,
                        surface_side=surface_side,
                        surface_side_code=surface_code,
                        is_grazing=False,
                    )
                    hit_step_limit = step_idx
                    break
                else:
                    if not is_grazing:
                        prior_crossings += 1

            if found_hit is not None:
                break

    # Compute sampled invariant maxima over accepted knots up to the physical termination point
    h0, s0 = _hamiltonian_and_scale(r0, theta0, y0[4:], spin)
    max_h_err = abs(h0)
    max_h_norm_err = abs(h0) / s0
    max_q_err = 0.0
    for idx in range(hit_step_limit + 1):
        yk = y_hist[:, idx]
        if yk[1] > r_plus and 0.0 < yk[2] < math.pi:
            inv_k = photon_conserved_quantities(float(yk[1]), float(yk[2]), yk[4:], spin)
            hk, sk = _hamiltonian_and_scale(float(yk[1]), float(yk[2]), yk[4:], spin)
            max_h_err = max(max_h_err, abs(hk))
            max_h_norm_err = max(max_h_norm_err, abs(hk) / sk)
            max_q_err = max(
                max_q_err,
                scaled_carter_drift(
                    inv_k.carter_constant,
                    init_inv.carter_constant,
                    init_inv.energy,
                ),
            )

    if found_hit is not None:
        # Also include invariant check at the interpolated hit point itself
        inv_hit = photon_conserved_quantities(
            found_hit.radius, half_pi, found_hit.momentum_covariant, spin
        )
        hh, sh = _hamiltonian_and_scale(
            found_hit.radius, half_pi, found_hit.momentum_covariant, spin
        )
        max_h_err = max(max_h_err, abs(hh))
        max_h_norm_err = max(max_h_norm_err, abs(hh) / sh)
        max_q_err = max(
            max_q_err,
            scaled_carter_drift(
                inv_hit.carter_constant,
                init_inv.carter_constant,
                init_inv.energy,
            ),
        )
        final_hit_state = np.array(
            [
                found_hit.emission_time,
                found_hit.radius,
                half_pi,
                found_hit.phi_raw,
                float(found_hit.momentum_covariant[0]),
                float(found_hit.momentum_covariant[1]),
                float(found_hit.momentum_covariant[2]),
                float(found_hit.momentum_covariant[3]),
            ],
            dtype=np.float64,
        )
        if found_hit.is_grazing:
            return DiskRayResult(
                status=DiskRayStatus.UNSUPPORTED_COORDINATE_BOUNDARY,
                reason=f"Grazing equatorial touch (|p_theta| <= {grazing_ptheta_tol:.2e}) at r={found_hit.radius:.6f}.",
                hit=found_hit,
                prior_equatorial_crossings=prior_crossings,
                final_affine_parameter=found_hit.affine_parameter,
                final_state=final_hit_state,
                rhs_evaluations=int(sol.nfev),
                initial_invariants=init_inv,
                sampled_max_abs_hamiltonian_error=max_h_err,
                sampled_max_normalized_hamiltonian_error=max_h_norm_err,
                sampled_max_scaled_carter_error=max_q_err,
            )

        turning_before_hit: float | None = None
        if sol.t_events is not None and len(sol.t_events) > 3 and len(sol.t_events[3]) > 0:
            valid_turns = [
                float(sol.y_events[3][i, 1])
                for i, t_ev in enumerate(sol.t_events[3])
                if float(t_ev) >= found_hit.affine_parameter
            ]
            if valid_turns:
                turning_before_hit = min(valid_turns)

        return DiskRayResult(
            status=DiskRayStatus.DISK_HIT,
            reason=(
                f"Opaque thin-disk hit at r={found_hit.radius:.6f} r_g "
                f"({found_hit.surface_side}, prior_crossings={prior_crossings})."
            ),
            hit=found_hit,
            prior_equatorial_crossings=prior_crossings,
            final_affine_parameter=found_hit.affine_parameter,
            final_state=final_hit_state,
            rhs_evaluations=int(sol.nfev),
            initial_invariants=init_inv,
            sampled_max_abs_hamiltonian_error=max_h_err,
            sampled_max_normalized_hamiltonian_error=max_h_norm_err,
            sampled_max_scaled_carter_error=max_q_err,
            turning_point_radius=turning_before_hit,
        )

    # No material disk hit occurred along the ray -> classify terminal boundary/budget outcome
    final_y = y_hist[:, -1].copy()
    final_lam = float(t_hist[-1])
    turning_r: float | None = None
    if sol.y_events is not None and len(sol.y_events) > 3 and len(sol.y_events[3]) > 0:
        turning_r = float(np.min(sol.y_events[3][:, 1]))

    if sol.status == 1:
        if len(sol.t_events[0]) > 0:
            status = DiskRayStatus.CAPTURED_NEAR_HORIZON
            reason = f"Crossed near-horizon buffer r_capture={r_capture:.8f} inward without hitting disk."
        elif len(sol.t_events[1]) > 0:
            status = DiskRayStatus.ESCAPED_BACKGROUND
            reason = f"Crossed background sphere r_background={r_bg:.2f} outward without hitting disk."
        elif len(sol.t_events[2]) > 0:
            status = DiskRayStatus.UNSUPPORTED_COORDINATE_BOUNDARY
            reason = f"Approached polar coordinate axis within axis_buffer={cfg.axis_buffer:.2e} rad."
        else:  # pragma: no cover
            status = DiskRayStatus.INTEGRATION_FAILURE
            reason = "Solver reported terminal event without matching event record."
    elif sol.status == 0:
        status = DiskRayStatus.BUDGET_EXHAUSTED
        reason = f"Reached max_affine_span={cfg.max_affine_span:.2f} without classification."
    else:
        near_pole = (
            final_y[2] <= 2.0 * cfg.axis_buffer
            or final_y[2] >= math.pi - 2.0 * cfg.axis_buffer
        )
        near_hor = final_y[1] <= r_capture + cfg.horizon_buffer
        if near_pole or near_hor:
            status = DiskRayStatus.UNSUPPORTED_COORDINATE_BOUNDARY
            reason = f"Step size collapsed near coordinate boundary: {sol.message}"
        else:
            status = DiskRayStatus.INTEGRATION_FAILURE
            reason = f"DOP853 integration failed (status={sol.status}): {sol.message}"

    return DiskRayResult(
        status=status,
        reason=reason,
        hit=None,
        prior_equatorial_crossings=prior_crossings,
        final_affine_parameter=final_lam,
        final_state=final_y,
        rhs_evaluations=int(sol.nfev),
        initial_invariants=init_inv,
        sampled_max_abs_hamiltonian_error=max_h_err,
        sampled_max_normalized_hamiltonian_error=max_h_norm_err,
        sampled_max_scaled_carter_error=max_q_err,
        turning_point_radius=turning_r,
    )


# ---------------------------------------------------------------------------
# Stage 1: Reusable Per-Pixel Geometry Transfer Cache
# ---------------------------------------------------------------------------
def _build_transfer_metadata(
    camera: PinholeCamera,
    frame: ZAMOFrame,
    chi: float,
    r_in_rg: float,
    r_out_rg: float,
    solver_cfg: GeodesicSolverConfig,
    completed: bool,
    elapsed_seconds: float,
    total_rhs_evaluations: int,
    engine: str = "reference_scalar_scipy_dop853",
    workers: int = 1,
) -> dict[str, Any]:
    return {
        "schema_version": TRANSFER_MAP_SCHEMA_VERSION,
        "code_fingerprint_sha256": geometry_code_fingerprint(),
        "engine": engine,
        "completed": bool(completed),
        "conventions": json.loads(json.dumps(TRANSFER_MAP_CONVENTIONS)),
        "spacetime": {
            "model": "Kerr",
            "dimensionless_spin_chi": float(chi),
        },
        "observer": {
            "observer_type": "ZAMO_FIDO",
            "t_observer_tg": float(camera.t_observer),
            "r_observer_rg": float(camera.r_observer),
            "inclination_deg_from_spin_axis": float(camera.inclination_deg),
            "phi_observer_rad": float(camera.phi_observer),
            "four_velocity_contravariant": [float(v) for v in frame.four_velocity],
            "lapse": float(frame.lapse),
            "frame_dragging_omega": float(frame.frame_dragging_omega),
        },
        "camera": {
            "vfov_deg": float(camera.vfov_deg),
            "width": int(camera.width),
            "height": int(camera.height),
        },
        "disk_geometry": {
            "equatorial_polar_angle_rad": 0.5 * math.pi,
            "r_in_rg": float(r_in_rg),
            "r_out_rg": float(r_out_rg),
            "opaque": True,
        },
        "solver": {
            "method": "DOP853",
            "rtol": float(solver_cfg.rtol),
            "atol": [float(v) for v in solver_cfg.resolved_atol()],
            "horizon_buffer_rg": float(solver_cfg.horizon_buffer),
            "background_radius_rg": float(solver_cfg.background_radius),
            "axis_buffer_rad": float(solver_cfg.axis_buffer),
            "max_affine_span": float(solver_cfg.max_affine_span),
            "max_rhs_evaluations": int(solver_cfg.max_rhs_evaluations),
            "max_step": None if math.isinf(solver_cfg.max_step) else float(solver_cfg.max_step),
        },
        "execution": {
            "elapsed_seconds": float(elapsed_seconds),
            "total_rhs_evaluations": int(total_rhs_evaluations),
            "workers": int(workers),
        },
        "reuse_limitations": (
            "Valid ONLY for the exact spin, observer state, camera view, and equatorial disk "
            "radial bounds (r_in_rg, r_out_rg) recorded above. Reusing this fixed-view map "
            "cannot simulate a moving camera, tilted/thick disk geometry, or time-varying plasma."
        ),
    }


@dataclass(frozen=True)
class DiskTransferMap:
    """Reusable per-pixel ray-to-disk geometric transfer data."""

    metadata: dict[str, Any]
    status_codes: np.ndarray
    hit_radius_rg: np.ndarray
    hit_phi_rad: np.ndarray
    emission_time_tg: np.ndarray
    hit_affine_parameter: np.ndarray
    observer_momentum_covariant: np.ndarray
    hit_momentum_covariant: np.ndarray
    surface_side_code: np.ndarray
    prior_equatorial_crossings: np.ndarray
    rhs_evaluations: np.ndarray
    sampled_max_abs_h_error: np.ndarray
    sampled_max_norm_h_error: np.ndarray
    sampled_max_scaled_q_error: np.ndarray

    @property
    def completed(self) -> bool:
        return bool(self.metadata.get("completed", False))

    @property
    def height(self) -> int:
        return int(self.status_codes.shape[0])

    @property
    def width(self) -> int:
        return int(self.status_codes.shape[1])

    def status_counts(self) -> dict[str, int]:
        return {
            status.value: int(np.sum(self.status_codes == code))
            for status, code in DISK_STATUS_TO_CODE.items()
        }


_TRANSFER_ARRAY_FIELDS: tuple[str, ...] = (
    "status_codes",
    "hit_radius_rg",
    "hit_phi_rad",
    "emission_time_tg",
    "hit_affine_parameter",
    "observer_momentum_covariant",
    "hit_momentum_covariant",
    "surface_side_code",
    "prior_equatorial_crossings",
    "rhs_evaluations",
    "sampled_max_abs_h_error",
    "sampled_max_norm_h_error",
    "sampled_max_scaled_q_error",
)


def _empty_transfer_arrays(h: int, w: int) -> dict[str, np.ndarray]:
    """Allocate per-pixel transfer arrays initialized to the 'uncomputed' state."""
    return {
        "status_codes": np.full((h, w), DISK_STATUS_TO_CODE[DiskRayStatus.UNCOMPUTED], dtype=np.uint8),
        "hit_radius_rg": np.full((h, w), np.nan, dtype=np.float64),
        "hit_phi_rad": np.full((h, w), np.nan, dtype=np.float64),
        "emission_time_tg": np.full((h, w), np.nan, dtype=np.float64),
        "hit_affine_parameter": np.full((h, w), np.nan, dtype=np.float64),
        "observer_momentum_covariant": np.full((h, w, 4), np.nan, dtype=np.float64),
        "hit_momentum_covariant": np.full((h, w, 4), np.nan, dtype=np.float64),
        "surface_side_code": np.zeros((h, w), dtype=np.int8),
        "prior_equatorial_crossings": np.full((h, w), -1, dtype=np.int32),
        "rhs_evaluations": np.zeros((h, w), dtype=np.int32),
        "sampled_max_abs_h_error": np.full((h, w), np.nan, dtype=np.float64),
        "sampled_max_norm_h_error": np.full((h, w), np.nan, dtype=np.float64),
        "sampled_max_scaled_q_error": np.full((h, w), np.nan, dtype=np.float64),
    }


def _trace_reference_row(
    args: tuple[PinholeCamera, float, float, float, GeodesicSolverConfig, int, float | None],
) -> dict[str, np.ndarray] | None:
    """Trace one image row with the scalar reference tracer (module-level so worker processes can run it).

    Returns ``None`` if the shared wall-clock ``deadline`` (``time.time()``) passed before the row started.
    """
    camera, spin, r_in_rg, r_out_rg, cfg, row, deadline = args
    if deadline is not None and time.time() >= deadline:
        return None
    frame = camera.build_frame(spin)
    out = _empty_transfer_arrays(1, camera.width)
    for col in range(camera.width):
        if deadline is not None and time.time() >= deadline:
            break
        ph = initialize_camera_photon(frame, camera.pixel_viewing_direction(row, col))
        res = trace_ray_with_thin_disk(ph, spin, r_in_rg, r_out_rg, cfg)
        out["status_codes"][0, col] = DISK_STATUS_TO_CODE[res.status]
        out["observer_momentum_covariant"][0, col, :] = ph.momentum_coord_covariant
        out["prior_equatorial_crossings"][0, col] = res.prior_equatorial_crossings
        out["rhs_evaluations"][0, col] = res.rhs_evaluations
        out["sampled_max_abs_h_error"][0, col] = res.sampled_max_abs_hamiltonian_error
        out["sampled_max_norm_h_error"][0, col] = res.sampled_max_normalized_hamiltonian_error
        out["sampled_max_scaled_q_error"][0, col] = res.sampled_max_scaled_carter_error
        if res.status == DiskRayStatus.DISK_HIT and res.hit is not None:
            out["hit_radius_rg"][0, col] = res.hit.radius
            out["hit_phi_rad"][0, col] = res.hit.phi_wrapped
            out["emission_time_tg"][0, col] = res.hit.emission_time
            out["hit_affine_parameter"][0, col] = res.hit.affine_parameter
            out["hit_momentum_covariant"][0, col, :] = res.hit.momentum_covariant
            out["surface_side_code"][0, col] = res.hit.surface_side_code
    return out


def compute_disk_transfer_map(
    camera: PinholeCamera,
    chi: float,
    r_in_rg: float,
    r_out_rg: float,
    solver_cfg: GeodesicSolverConfig | None = None,
    *,
    max_wall_seconds: float | None = None,
    workers: int = 1,
) -> DiskTransferMap:
    """Trace all pixels of ``camera`` with the scalar reference tracer and build a ``DiskTransferMap``.

    ``workers > 1`` distributes image rows over CPU processes. Every ray runs the identical
    reference code path, so results are bit-for-bit equal to ``workers = 1`` (tested).
    On Windows (spawned workers) the calling script must use an ``if __name__ == "__main__":`` guard.
    """
    spin = validate_spin(chi)
    cfg = solver_cfg if solver_cfg is not None else GeodesicSolverConfig()
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError(f"workers must be a positive integer, got {workers!r}.")
    frame = camera.build_frame(spin)
    h, w = camera.height, camera.width
    arrays = _empty_transfer_arrays(h, w)

    t_start = time.perf_counter()
    deadline = None if max_wall_seconds is None else time.time() + max_wall_seconds
    tasks = [(camera, spin, r_in_rg, r_out_rg, cfg, row, deadline) for row in range(h)]
    if workers == 1:
        rows_out = [_trace_reference_row(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows_out = list(pool.map(_trace_reference_row, tasks))

    for row, row_arrays in enumerate(rows_out):
        if row_arrays is None:
            continue
        for name in _TRANSFER_ARRAY_FIELDS:
            arrays[name][row] = row_arrays[name][0]

    uncomputed = DISK_STATUS_TO_CODE[DiskRayStatus.UNCOMPUTED]
    elapsed = time.perf_counter() - t_start
    meta = _build_transfer_metadata(
        camera=camera,
        frame=frame,
        chi=spin,
        r_in_rg=r_in_rg,
        r_out_rg=r_out_rg,
        solver_cfg=cfg,
        completed=not bool(np.any(arrays["status_codes"] == uncomputed)),
        elapsed_seconds=elapsed,
        total_rhs_evaluations=int(np.sum(arrays["rhs_evaluations"], dtype=np.int64)),
        workers=workers,
    )
    return DiskTransferMap(metadata=meta, **arrays)


def save_disk_transfer_map(transfer_map: DiskTransferMap, npz_path: Path | str) -> tuple[Path, Path]:
    """Save ``DiskTransferMap`` arrays to ``.npz`` and human-readable metadata to ``.json``."""
    path = Path(npz_path)
    if path.suffix.lower() != ".npz":
        path = path.with_suffix(".npz")
    json_path = path.with_suffix(".json")
    meta_json_str = json.dumps(transfer_map.metadata, indent=2)

    np.savez_compressed(
        path,
        metadata_json=np.array(meta_json_str),
        status_codes=transfer_map.status_codes,
        hit_radius_rg=transfer_map.hit_radius_rg,
        hit_phi_rad=transfer_map.hit_phi_rad,
        emission_time_tg=transfer_map.emission_time_tg,
        hit_affine_parameter=transfer_map.hit_affine_parameter,
        observer_momentum_covariant=transfer_map.observer_momentum_covariant,
        hit_momentum_covariant=transfer_map.hit_momentum_covariant,
        surface_side_code=transfer_map.surface_side_code,
        prior_equatorial_crossings=transfer_map.prior_equatorial_crossings,
        rhs_evaluations=transfer_map.rhs_evaluations,
        sampled_max_abs_h_error=transfer_map.sampled_max_abs_h_error,
        sampled_max_norm_h_error=transfer_map.sampled_max_norm_h_error,
        sampled_max_scaled_q_error=transfer_map.sampled_max_scaled_q_error,
    )
    json_path.write_text(meta_json_str + "\n", encoding="utf-8")
    return path, json_path


def _validate_loaded_transfer_structure(tmap: DiskTransferMap, *, allow_incomplete: bool) -> None:
    meta = tmap.metadata
    if not isinstance(meta, dict):
        raise ValueError("Transfer map metadata must be a dictionary.")
    if meta.get("schema_version") != TRANSFER_MAP_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported transfer map schema_version={meta.get('schema_version')!r}; "
            f"expected {TRANSFER_MAP_SCHEMA_VERSION!r}."
        )
    for section in ("conventions", "spacetime", "observer", "camera", "disk_geometry", "solver"):
        if not isinstance(meta.get(section), dict):
            raise ValueError(f"Transfer map metadata missing required section {section!r}.")
    if meta.get("code_fingerprint_sha256") != geometry_code_fingerprint():
        raise ValueError(
            "Transfer map was produced by different geometry code (code_fingerprint_sha256 mismatch); "
            "stale geometry must be retraced."
        )
    if meta["conventions"] != TRANSFER_MAP_CONVENTIONS:
        raise ValueError("Transfer map conventions (camera orientation / sampling pattern) do not match.")

    cam = meta["camera"]
    w = cam.get("width")
    h = cam.get("height")
    if not isinstance(w, int) or not isinstance(h, int) or w <= 0 or h <= 0:
        raise ValueError("Transfer map camera dimensions must be positive integers.")

    expected_2d = (h, w)
    for arr, name in (
        (tmap.status_codes, "status_codes"),
        (tmap.hit_radius_rg, "hit_radius_rg"),
        (tmap.hit_phi_rad, "hit_phi_rad"),
        (tmap.emission_time_tg, "emission_time_tg"),
        (tmap.hit_affine_parameter, "hit_affine_parameter"),
        (tmap.surface_side_code, "surface_side_code"),
        (tmap.prior_equatorial_crossings, "prior_equatorial_crossings"),
        (tmap.rhs_evaluations, "rhs_evaluations"),
        (tmap.sampled_max_abs_h_error, "sampled_max_abs_h_error"),
        (tmap.sampled_max_norm_h_error, "sampled_max_norm_h_error"),
        (tmap.sampled_max_scaled_q_error, "sampled_max_scaled_q_error"),
    ):
        if arr.shape != expected_2d:
            raise ValueError(f"Array {name!r} has shape {arr.shape}, expected {expected_2d}.")
    for arr4, name4 in (
        (tmap.observer_momentum_covariant, "observer_momentum_covariant"),
        (tmap.hit_momentum_covariant, "hit_momentum_covariant"),
    ):
        if arr4.shape != (h, w, 4):
            raise ValueError(f"Array {name4!r} has shape {arr4.shape}, expected {(h, w, 4)}.")

    if not allow_incomplete:
        if not tmap.completed:
            raise ValueError("Transfer map is marked incomplete (completed=False).")
        if np.any(tmap.status_codes == DISK_STATUS_TO_CODE[DiskRayStatus.UNCOMPUTED]):
            raise ValueError("Transfer map contains uncomputed pixels.")


def load_disk_transfer_map(
    npz_path: Path | str,
    *,
    allow_incomplete: bool = False,
) -> DiskTransferMap:
    """Load and structurally validate a saved ``DiskTransferMap`` from ``.npz``."""
    path = Path(npz_path)
    if not path.is_file():
        raise FileNotFoundError(f"Transfer map file not found: {path}")

    required_keys = {
        "metadata_json",
        "status_codes",
        "hit_radius_rg",
        "hit_phi_rad",
        "emission_time_tg",
        "hit_affine_parameter",
        "observer_momentum_covariant",
        "hit_momentum_covariant",
        "surface_side_code",
        "prior_equatorial_crossings",
        "rhs_evaluations",
        "sampled_max_abs_h_error",
        "sampled_max_norm_h_error",
        "sampled_max_scaled_q_error",
    }
    with np.load(path, allow_pickle=False) as data:
        missing = required_keys - set(data.files)
        if missing:
            raise ValueError(f"Transfer map archive missing required arrays: {sorted(missing)}.")
        meta = json.loads(str(data["metadata_json"].item()))
        tmap = DiskTransferMap(
            metadata=meta,
            status_codes=np.array(data["status_codes"], dtype=np.uint8),
            hit_radius_rg=np.array(data["hit_radius_rg"], dtype=np.float64),
            hit_phi_rad=np.array(data["hit_phi_rad"], dtype=np.float64),
            emission_time_tg=np.array(data["emission_time_tg"], dtype=np.float64),
            hit_affine_parameter=np.array(data["hit_affine_parameter"], dtype=np.float64),
            observer_momentum_covariant=np.array(data["observer_momentum_covariant"], dtype=np.float64),
            hit_momentum_covariant=np.array(data["hit_momentum_covariant"], dtype=np.float64),
            surface_side_code=np.array(data["surface_side_code"], dtype=np.int8),
            prior_equatorial_crossings=np.array(data["prior_equatorial_crossings"], dtype=np.int32),
            rhs_evaluations=np.array(data["rhs_evaluations"], dtype=np.int32),
            sampled_max_abs_h_error=np.array(data["sampled_max_abs_h_error"], dtype=np.float64),
            sampled_max_norm_h_error=np.array(data["sampled_max_norm_h_error"], dtype=np.float64),
            sampled_max_scaled_q_error=np.array(data["sampled_max_scaled_q_error"], dtype=np.float64),
        )
    _validate_loaded_transfer_structure(tmap, allow_incomplete=allow_incomplete)
    return tmap


def validate_transfer_map_compatibility(
    transfer_map: DiskTransferMap,
    disk_model: ThinDiskModel,
    *,
    camera: PinholeCamera | None = None,
    solver_cfg: GeodesicSolverConfig | None = None,
    allow_incomplete: bool = False,
) -> None:
    """Verify that ``transfer_map`` can validly be reused for ``disk_model`` (and optional camera/solver)."""
    _validate_loaded_transfer_structure(transfer_map, allow_incomplete=allow_incomplete)
    meta = transfer_map.metadata

    cached_chi = float(meta["spacetime"]["dimensionless_spin_chi"])
    if not math.isclose(cached_chi, disk_model.chi, rel_tol=0.0, abs_tol=1e-14):
        raise ValueError(
            f"Incompatible spin chi: transfer map has {cached_chi}, disk_model has {disk_model.chi}."
        )

    cached_rin = float(meta["disk_geometry"]["r_in_rg"])
    cached_rout = float(meta["disk_geometry"]["r_out_rg"])
    model_rin = float(disk_model.r_in_rg)  # type: ignore[arg-type]
    if not math.isclose(cached_rin, model_rin, rel_tol=1e-13, abs_tol=1e-13):
        raise ValueError(
            f"Incompatible disk inner edge r_in_rg: transfer map has {cached_rin:.12g}, "
            f"disk_model has {model_rin:.12g}."
        )
    if not math.isclose(cached_rout, disk_model.r_out_rg, rel_tol=1e-13, abs_tol=1e-13):
        raise ValueError(
            f"Incompatible disk outer edge r_out_rg: transfer map has {cached_rout:.12g}, "
            f"disk_model has {disk_model.r_out_rg:.12g}."
        )

    if camera is not None:
        obs = meta["observer"]
        cam = meta["camera"]
        if (
            int(cam["width"]) != camera.width
            or int(cam["height"]) != camera.height
            or not math.isclose(float(cam["vfov_deg"]), camera.vfov_deg, rel_tol=0.0, abs_tol=1e-12)
            or not math.isclose(float(obs["r_observer_rg"]), camera.r_observer, rel_tol=0.0, abs_tol=1e-12)
            or not math.isclose(
                float(obs["inclination_deg_from_spin_axis"]),
                camera.inclination_deg,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
            or not math.isclose(
                float(obs["phi_observer_rad"]), camera.phi_observer, rel_tol=0.0, abs_tol=1e-12
            )
            or not math.isclose(
                float(obs["t_observer_tg"]), camera.t_observer, rel_tol=0.0, abs_tol=1e-12
            )
        ):
            raise ValueError("Transfer map observer/camera geometry does not match requested camera.")

    if solver_cfg is not None:
        sol_meta = meta["solver"]
        expected_max_step = None if math.isinf(solver_cfg.max_step) else float(solver_cfg.max_step)
        if (
            not math.isclose(float(sol_meta["rtol"]), solver_cfg.rtol, rel_tol=1e-12, abs_tol=0.0)
            or not np.allclose(sol_meta["atol"], solver_cfg.resolved_atol(), rtol=1e-12, atol=0.0)
            or not math.isclose(
                float(sol_meta["horizon_buffer_rg"]), solver_cfg.horizon_buffer, rel_tol=1e-12, abs_tol=0.0
            )
            or not math.isclose(
                float(sol_meta["background_radius_rg"]),
                solver_cfg.background_radius,
                rel_tol=1e-12,
                abs_tol=0.0,
            )
            or not math.isclose(
                float(sol_meta["axis_buffer_rad"]), solver_cfg.axis_buffer, rel_tol=1e-12, abs_tol=0.0
            )
            or not math.isclose(
                float(sol_meta["max_affine_span"]), solver_cfg.max_affine_span, rel_tol=1e-12, abs_tol=0.0
            )
            or int(sol_meta["max_rhs_evaluations"]) != solver_cfg.max_rhs_evaluations
            or sol_meta["max_step"] != expected_max_step
        ):
            raise ValueError("Transfer map solver settings do not match requested solver_cfg.")


# ---------------------------------------------------------------------------
# Stage 2: Emission & Relativistic Frequency-Shift Evaluation
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DiskEmissionEvaluation:
    """Evaluated surface emission, frequency shift, and observed intensity on a ``DiskTransferMap``."""

    status_codes: np.ndarray
    emitted_flux_w_m2: np.ndarray
    effective_temperature_k: np.ndarray
    emitted_bolometric_intensity_w_m2_sr: np.ndarray
    frequency_shift_g: np.ndarray
    observed_bolometric_intensity_w_m2_sr: np.ndarray


def evaluate_disk_emission_on_transfer_map(
    transfer_map: DiskTransferMap,
    disk_model: ThinDiskModel,
    *,
    allow_incomplete: bool = False,
    use_interpolation: bool = True,
    camera: PinholeCamera | None = None,
    solver_cfg: GeodesicSolverConfig | None = None,
) -> DiskEmissionEvaluation:
    """Evaluate disk flux, ``T_eff``, ``g``, and ``I_bol,obs = g^4 I_bol,emit`` without retracing rays.

    Pass the intended ``camera`` and ``solver_cfg`` when reusing a saved map so that a map
    traced for a different view or solver configuration is rejected instead of rendered.
    """
    validate_transfer_map_compatibility(
        transfer_map,
        disk_model,
        camera=camera,
        solver_cfg=solver_cfg,
        allow_incomplete=allow_incomplete,
    )
    h, w = transfer_map.height, transfer_map.width
    u_obs = np.asarray(
        transfer_map.metadata["observer"]["four_velocity_contravariant"], dtype=np.float64
    )

    em_flux = np.full((h, w), np.nan, dtype=np.float64)
    t_eff = np.full((h, w), np.nan, dtype=np.float64)
    em_ibol = np.full((h, w), np.nan, dtype=np.float64)
    g_map = np.full((h, w), np.nan, dtype=np.float64)
    obs_ibol = np.full((h, w), np.nan, dtype=np.float64)

    hit_code = DISK_STATUS_TO_CODE[DiskRayStatus.DISK_HIT]
    valid_dark_codes = (
        DISK_STATUS_TO_CODE[DiskRayStatus.CAPTURED_NEAR_HORIZON],
        DISK_STATUS_TO_CODE[DiskRayStatus.ESCAPED_BACKGROUND],
    )

    for row in range(h):
        for col in range(w):
            code = int(transfer_map.status_codes[row, col])
            if code in valid_dark_codes:
                em_flux[row, col] = 0.0
                t_eff[row, col] = 0.0
                em_ibol[row, col] = 0.0
                obs_ibol[row, col] = 0.0
            elif code == hit_code:
                r_hit = float(transfer_map.hit_radius_rg[row, col])
                orb = disk_model.orbit_at(r_hit)
                p_obs = transfer_map.observer_momentum_covariant[row, col]
                p_hit = transfer_map.hit_momentum_covariant[row, col]
                g_val, _, _ = photon_frequency_shift(
                    p_obs, u_obs, p_hit, orb.four_velocity_contravariant
                )

                f_val = disk_model.emitted_flux_w_m2(r_hit, use_interpolation=use_interpolation)
                t_val = (f_val / 5.6703744191844314e-08) ** 0.25 if f_val > 0.0 else 0.0
                i_em = f_val / math.pi
                i_obs = observed_bolometric_intensity(g_val, i_em)

                em_flux[row, col] = f_val
                t_eff[row, col] = t_val
                em_ibol[row, col] = i_em
                g_map[row, col] = g_val
                obs_ibol[row, col] = i_obs

    return DiskEmissionEvaluation(
        status_codes=transfer_map.status_codes.copy(),
        emitted_flux_w_m2=em_flux,
        effective_temperature_k=t_eff,
        emitted_bolometric_intensity_w_m2_sr=em_ibol,
        frequency_shift_g=g_map,
        observed_bolometric_intensity_w_m2_sr=obs_ibol,
    )


# ---------------------------------------------------------------------------
# Stage 3: Documented Global Display Mapping & Diagnostic False-Color Map
# ---------------------------------------------------------------------------
def render_grayscale_brightness_rgb(
    evaluation: DiskEmissionEvaluation,
    *,
    exposure_scale: float = 1.0,
    gamma: float = 2.2,
    reference_max_intensity: float | None = None,
) -> tuple[np.ndarray, dict[str, float | str]]:
    """Map linear ``I_bol,obs`` to neutral grayscale ``uint8`` RGB without retracing geometry.

    Mapping:
        ``normalized = clip(exposure_scale * I_bol,obs / I_ref, 0, 1)``
        ``gray = round(255 * normalized**(1 / gamma))``
    Valid zero-radiance background/captured pixels map to ``(0, 0, 0)`` black; failed,
    boundary-stopped, budget-exhausted, or uncomputed pixels receive explicit non-grayscale
    diagnostic colors so non-valid pixels never masquerade as valid dark background.
    """
    if exposure_scale <= 0.0 or not math.isfinite(exposure_scale):
        raise ValueError(f"exposure_scale must be positive and finite, got {exposure_scale!r}.")
    if gamma <= 0.0 or not math.isfinite(gamma):
        raise ValueError(f"gamma must be positive and finite, got {gamma!r}.")

    obs = evaluation.observed_bolometric_intensity_w_m2_sr
    finite_pos = obs[np.isfinite(obs) & (obs > 0.0)]
    if reference_max_intensity is not None:
        i_ref = float(reference_max_intensity)
        if i_ref <= 0.0 or not math.isfinite(i_ref):
            raise ValueError("reference_max_intensity must be finite and strictly positive.")
    else:
        i_ref = float(np.max(finite_pos)) if finite_pos.size > 0 else 1.0

    h, w = obs.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    inv_gamma = 1.0 / gamma

    for row in range(h):
        for col in range(w):
            code = int(evaluation.status_codes[row, col])
            status = CODE_TO_DISK_STATUS[code]
            if status in NON_VALID_DIAGNOSTIC_RGB:
                rgb[row, col] = NON_VALID_DIAGNOSTIC_RGB[status]
            else:
                val = float(obs[row, col])
                if val > 0.0 and math.isfinite(val):
                    norm = min(1.0, max(0.0, (exposure_scale * val) / i_ref))
                    level = int(round(255.0 * (norm**inv_gamma)))
                    rgb[row, col] = (level, level, level)
                else:
                    rgb[row, col] = (0, 0, 0)

    mapping_info: dict[str, float | str] = {
        "mapping_type": "global_peak_normalized_power_law_grayscale",
        "formula": "round(255 * clip(exposure_scale * I_bol_obs / I_ref, 0, 1) ** (1 / gamma))",
        "reference_max_intensity_w_m2_sr": i_ref,
        "exposure_scale": float(exposure_scale),
        "gamma": float(gamma),
    }
    return rgb, mapping_info


def render_frequency_shift_diagnostic_rgb(
    evaluation: DiskEmissionEvaluation,
    *,
    g_min: float = 0.4,
    g_max: float = 1.6,
) -> tuple[np.ndarray, dict[str, float | str]]:
    """Render a clearly labeled false-color diagnostic map of ``g = nu_obs / nu_emit``.

    - ``g < 1`` (net redshift): red-to-white diverging ramp across ``[g_min, 1.0]``.
    - ``g = 1`` (unshifted): neutral off-white ``(245, 245, 245)``.
    - ``g > 1`` (net Doppler blueshift): white-to-blue ramp across ``[1.0, g_max]``.
    - Valid non-disk pixels (escaped / captured without disk hit): dark slate ``(18, 20, 26)``.
    - Failed / unresolved / uncomputed pixels: distinct diagnostic markings.
    """
    if not (0.0 < g_min < 1.0 < g_max):
        raise ValueError(f"Expected 0 < g_min < 1 < g_max, got ({g_min}, {g_max}).")

    g_arr = evaluation.frequency_shift_g
    h, w = g_arr.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    hit_code = DISK_STATUS_TO_CODE[DiskRayStatus.DISK_HIT]

    for row in range(h):
        for col in range(w):
            code = int(evaluation.status_codes[row, col])
            status = CODE_TO_DISK_STATUS[code]
            if status in NON_VALID_DIAGNOSTIC_RGB:
                rgb[row, col] = NON_VALID_DIAGNOSTIC_RGB[status]
            elif code == hit_code:
                g_val = float(g_arr[row, col])
                if g_val <= 1.0:
                    t = min(1.0, max(0.0, (1.0 - g_val) / (1.0 - g_min)))
                    r_ch = int(round(245.0 - 45.0 * t))
                    g_ch = int(round(245.0 * (1.0 - 0.82 * t)))
                    b_ch = int(round(245.0 * (1.0 - 0.88 * t)))
                else:
                    t = min(1.0, max(0.0, (g_val - 1.0) / (g_max - 1.0)))
                    r_ch = int(round(245.0 * (1.0 - 0.88 * t)))
                    g_ch = int(round(245.0 * (1.0 - 0.55 * t)))
                    b_ch = int(round(245.0 + 10.0 * t))
                rgb[row, col] = (r_ch, g_ch, b_ch)
            else:
                rgb[row, col] = (18, 20, 26)

    info: dict[str, float | str] = {
        "diagnostic_type": "false_color_diverging_frequency_shift_g",
        "disclaimer": "False-color diagnostic map of g = nu_obs / nu_emit; NOT a simulated visible-light photograph.",
        "g_min_clamped_red": float(g_min),
        "g_neutral_white": 1.0,
        "g_max_clamped_blue": float(g_max),
    }
    return rgb, info


def write_rgb_png(path: Path | str, rgb: np.ndarray) -> None:
    """Write an 8-bit ``(H, W, 3)`` ``uint8`` array as a lossless PNG using stdlib ``zlib``."""
    out_path = Path(path)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB array of shape (H, W, 3).")
    height, width, _ = rgb.shape

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    raw_rows = b"".join(b"\x00" + rgb[row].tobytes() for row in range(height))
    compressed = zlib.compress(raw_rows, level=9)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", compressed)
        + _chunk(b"IEND", b"")
    )
    out_path.write_bytes(png_bytes)


def nearest_neighbor_upscale(rgb: np.ndarray, factor: int) -> np.ndarray:
    """Enlarge an RGB image by exact integer pixel replication (non-generative)."""
    if isinstance(factor, bool) or not isinstance(factor, int) or factor <= 0:
        raise ValueError("factor must be a positive integer.")
    return np.repeat(np.repeat(rgb, factor, axis=0), factor, axis=1)
