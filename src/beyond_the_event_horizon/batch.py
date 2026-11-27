"""Batched (array-vectorized) DOP853 thin-disk ray tracer with exact equatorial-crossing scheduling.

``transfer.trace_ray_with_thin_disk`` remains the trusted scalar reference. This engine uses the
same Hamiltonian equations (``_inverse_and_partials_scalar`` evaluated element-wise on arrays), the
same SciPy DOP853 Butcher tableau, error norm and step-size controller, the same termination
thresholds, and the same opaque first-hit rule, but advances many rays per NumPy operation.

Equatorial crossings (``mino_time_polar_schedule_v1``)
------------------------------------------------------
In Kerr the polar motion separates exactly in Mino time ``sigma`` (``d sigma / d lambda = 1/Sigma``):
``(du/d sigma)^2 = Q - (Q + L^2 - a^2 E^2) u^2 - a^2 E^2 u^4`` with ``u = cos(theta)``. For ``Q > 0``
``u`` oscillates symmetrically between ``+-u_+`` and crosses ``u = 0`` at Mino times spaced by
exactly the half-period ``P = 2 K(m) / sqrt(alpha)`` (closed-form elliptic integrals of the
conserved ``E, L, Q``); for ``Q <= 0`` it never crosses in finite Mino time. The engine integrates
``sigma`` with the ray, so the number of crossings inside any accepted step is counted exactly from
the step's Mino-time interval ``(tau_a, tau_b]`` (``tau = -sigma`` grows along backward tracing),
including two or more crossings whose endpoints lie on the same side of the plane. Half-open
intervals prevent double counting of step-boundary roots. Each scheduled crossing is processed in
backward order: (A) bracketed Newton on Mino time, (B) Newton refinement of ``theta = pi/2`` limited
to a quarter period, and (C) a consistency check ``|theta(tau_n) - pi/2|`` between the integrated
trajectory and the conserved-quantity schedule, plus an endpoint sign-parity check.

Any ray whose localization does not converge or whose checks fail is retraced once with a stricter
fallback configuration (recorded in ``fallback_used``); if it still fails it is returned as
``UNRESOLVED_CROSSING``. No intersection is ever invented.

Remaining differences from the reference (measured and tested, never assumed): the reference
scans 8 dense-output sub-nodes per step instead of a schedule, integrates to a boundary before
scanning (this engine stops at the first hit), and records turning-point radii (this engine does not).
"""

from __future__ import annotations

import dataclasses
import math
import time
from typing import Any, Sequence

import numpy as np

# shortcut: private SciPy module holding the DOP853 tableau (SciPy pinned in requirements.txt);
# vendor the coefficients if a SciPy upgrade moves it.
from scipy.integrate._ivp import dop853_coefficients as _dc
from scipy.special import ellipk, ellipkinc

from beyond_the_event_horizon.geodesics import GeodesicSolverConfig, _inverse_and_partials_scalar
from beyond_the_event_horizon.kerr import outer_horizon_radius, validate_spin
from beyond_the_event_horizon.observer import InitialPhoton, PinholeCamera, initialize_camera_photon
from beyond_the_event_horizon.transfer import (
    _TRANSFER_ARRAY_FIELDS,
    DISK_STATUS_TO_CODE,
    DiskRayStatus,
    DiskTransferMap,
    _build_transfer_metadata,
    _empty_transfer_arrays,
)

BATCHED_ENGINE_NAME: str = "batched_numpy_dop853_mino_schedule"

_N_STAGES = 12
_A = _dc.A[:_N_STAGES, :_N_STAGES]
_B = _dc.B
_C = _dc.C[:_N_STAGES]
_E3 = _dc.E3
_E5 = _dc.E5
_SAFETY, _MIN_FACTOR, _MAX_FACTOR = 0.9, 0.2, 10.0
_ERROR_EXPONENT = -1.0 / 8.0  # DOP853 error estimator order 7
_HALF_PI = 0.5 * math.pi
_CODE = {status: DISK_STATUS_TO_CODE[status] for status in DiskRayStatus}
_SIGMA = 8  # state column holding Mino time sigma
_THETA_ROOT_TOL = 1e-13  # rad; |theta - pi/2| at an accepted crossing
_MAX_PHASE_B_FRACTION = 1.25  # theta-root may sit just past a step end whose tau owns it


def batched_intersection_settings(
    *,
    localization_max_iter: int = 40,
    schedule_residual_tol_rad: float = 1e-7,
    fallback: bool = True,
) -> dict[str, Any]:
    """Return the crossing-detection controls recorded in (and validated against) transfer maps."""
    return {
        "crossing_detection": "mino_time_polar_schedule_v1",
        "coplanar_buffer_rad": 1e-8,
        "grazing_ptheta_tol": 1e-12,
        "localization_max_iter": int(localization_max_iter),
        "theta_root_tol_rad": _THETA_ROOT_TOL,
        "schedule_residual_tol_rad": float(schedule_residual_tol_rad),
        "fallback": (
            {"rtol_factor": 1e-2, "rtol_floor": 1e-13, "max_step": 1.0, "max_rhs_factor": 10}
            if fallback
            else None
        ),
    }


def _fallback_config(cfg: GeodesicSolverConfig, spec: dict[str, Any]) -> GeodesicSolverConfig:
    factor = spec["rtol_factor"]
    return dataclasses.replace(
        cfg,
        rtol=max(cfg.rtol * factor, spec["rtol_floor"]),
        atol=None if cfg.atol is None else tuple(a * factor for a in cfg.atol),
        max_step=min(cfg.max_step, spec["max_step"]),
        max_rhs_evaluations=cfg.max_rhs_evaluations * spec["max_rhs_factor"],
    )


def _rhs(y: np.ndarray, spin: float, r_plus: float) -> np.ndarray:
    """Hamiltonian equations plus ``d sigma/d lambda = 1/Sigma`` for ``(n, 9)`` states.

    Rows outside the exterior domain are NaN (as in the reference), forcing step rejection.
    """
    r = y[:, 1]
    th = y[:, 2]
    with np.errstate(all="ignore"):
        g, dr, dth = _inverse_and_partials_scalar(r, th, spin, np)
        p_t, p_r, p_th, p_ph = y[:, 4], y[:, 5], y[:, 6], y[:, 7]
        pt2 = p_t * p_t
        two_pt_pph = 2.0 * p_t * p_ph
        pr2 = p_r * p_r
        pth2 = p_th * p_th
        pph2 = p_ph * p_ph
        out = np.zeros_like(y)
        out[:, 0] = g[0] * p_t + g[1] * p_ph
        out[:, 1] = g[2] * p_r
        out[:, 2] = g[3] * p_th
        out[:, 3] = g[1] * p_t + g[4] * p_ph
        out[:, 5] = -0.5 * (dr[0] * pt2 + dr[1] * two_pt_pph + dr[2] * pr2 + dr[3] * pth2 + dr[4] * pph2)
        out[:, 6] = -0.5 * (dth[0] * pt2 + dth[1] * two_pt_pph + dth[2] * pr2 + dth[3] * pth2 + dth[4] * pph2)
        out[:, _SIGMA] = g[3]  # g^{theta theta} = 1 / Sigma
        bad = (
            ~(np.isfinite(r) & np.isfinite(th))
            | (r <= r_plus)
            | (th <= 0.0)
            | (th >= math.pi)
            | (r * r - 2.0 * r + spin * spin <= 0.0)
        )
    out[bad] = np.nan
    return out


def _dop853_step(
    y: np.ndarray, f: np.ndarray, h: np.ndarray, spin: float, r_plus: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One DOP853 step per row with per-row step ``h`` (mirrors ``scipy.integrate._ivp.rk.rk_step``)."""
    k = np.empty((_N_STAGES + 1,) + y.shape, dtype=np.float64)
    k[0] = f
    hc = h[:, None]
    for s in range(1, _N_STAGES):
        dy = np.tensordot(_A[s, :s], k[:s], axes=1) * hc
        k[s] = _rhs(y + dy, spin, r_plus)
    y_new = y + hc * np.tensordot(_B, k[:_N_STAGES], axes=1)
    f_new = _rhs(y_new, spin, r_plus)
    k[-1] = f_new
    return y_new, f_new, k


def _error_norm(k: np.ndarray, h: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Per-row DOP853 error norm (mirrors ``DOP853._estimate_error_norm``); NaN propagates to rejection."""
    err5 = np.sum((np.tensordot(_E5, k, axes=1) / scale) ** 2, axis=1)
    err3 = np.sum((np.tensordot(_E3, k, axes=1) / scale) ** 2, axis=1)
    with np.errstate(all="ignore"):
        norm = np.abs(h) * err5 / np.sqrt((err5 + 0.01 * err3) * scale.shape[1])
    return np.where((err5 == 0.0) & (err3 == 0.0), 0.0, norm)


def _initial_step(
    y0: np.ndarray, f0: np.ndarray, rtol: float, atol: np.ndarray, span: float, max_step: float,
    spin: float, r_plus: float,
) -> np.ndarray:
    """Per-row initial step size (mirrors ``scipy.integrate._ivp.common.select_initial_step``, order 7)."""
    n = y0.shape[1]
    scale = atol + np.abs(y0) * rtol
    d0 = np.linalg.norm(y0 / scale, axis=1) / math.sqrt(n)
    d1 = np.linalg.norm(f0 / scale, axis=1) / math.sqrt(n)
    with np.errstate(all="ignore"):
        h0 = np.where((d0 < 1e-5) | (d1 < 1e-5), 1e-6, 0.01 * d0 / d1)
    h0 = np.minimum(h0, span)
    f1 = _rhs(y0 - h0[:, None] * f0, spin, r_plus)
    d2 = np.linalg.norm((f1 - f0) / scale, axis=1) / math.sqrt(n) / h0
    with np.errstate(all="ignore"):
        h1 = np.where(
            (d1 <= 1e-15) & (d2 <= 1e-15),
            np.maximum(1e-6, h0 * 1e-3),
            (0.01 / np.maximum(d1, d2)) ** (1.0 / 8.0),
        )
    return np.minimum(np.minimum(100.0 * h0, h1), min(span, max_step))


def _invariant_errors(
    y: np.ndarray, spin: float, q0: np.ndarray, energy: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(|H|, |H| / term-sum scale, scaled Carter drift)`` with the reference definitions."""
    g, _, _ = _inverse_and_partials_scalar(y[:, 1], y[:, 2], spin, np)
    p_t, p_r, p_th, p_ph = y[:, 4], y[:, 5], y[:, 6], y[:, 7]
    terms = (
        0.5 * g[0] * p_t * p_t,
        g[1] * p_t * p_ph,
        0.5 * g[2] * p_r * p_r,
        0.5 * g[3] * p_th * p_th,
        0.5 * g[4] * p_ph * p_ph,
    )
    h_val = terms[0] + terms[1] + terms[2] + terms[3] + terms[4]
    scale = np.maximum(1.0, sum(np.abs(t) for t in terms))
    sin_t = np.sin(y[:, 2])
    cos_t = np.cos(y[:, 2])
    lz = p_ph
    q_val = p_th * p_th + cos_t * cos_t * (lz * lz / (sin_t * sin_t) - spin * spin * energy * energy)
    q_err = np.abs(q_val - q0) / np.maximum(np.maximum(1.0, np.abs(q0)), energy * energy)
    return np.abs(h_val), np.abs(h_val) / scale, q_err


def polar_crossing_schedule(
    theta: np.ndarray, p_theta: np.ndarray, energy: np.ndarray, lz: np.ndarray, spin: float
) -> dict[str, np.ndarray]:
    """Exact Mino-time schedule of equatorial crossings for backward tracing from the initial state.

    Returns per-ray ``carter_q``, ``u_plus_sq`` (``cos^2`` of the polar turning angle), ``period``
    (Mino time between successive crossings), ``tau_first`` (Mino time of the first crossing,
    ``tau = -sigma``), and ``crosses`` (``Q > 0``). Crossing ``n >= 0`` occurs at
    ``tau_first + n * period``; polar turning points occur at ``tau_first - period/2 + k * period``.
    """
    u0 = np.cos(theta)
    sin2 = np.sin(theta) ** 2
    q = p_theta * p_theta + u0 * u0 * (lz * lz / sin2 - spin * spin * energy * energy)
    c = spin * spin * energy * energy
    b = q + lz * lz - c
    crosses = q > 0.0
    with np.errstate(all="ignore"):
        up2 = np.where(crosses, 2.0 * q / (b + np.sqrt(b * b + 4.0 * c * q)), 0.0)
        alpha = q / up2
        m = -c * up2 / alpha
        quarter = ellipk(m) / np.sqrt(alpha)
        # u = u_+ sin(phi). arcsin(|u0|/u_+) loses ~sqrt(eps) near a turning point, so use the exact
        # identity u_+^2 - u0^2 = sin^2(theta0) p_theta^2 / (alpha + c u0^2) and arctan2 instead.
        gap = np.sqrt(sin2 * p_theta * p_theta / (alpha + c * u0 * u0))
        phi0 = np.arctan2(np.abs(u0), gap)
        f0 = ellipkinc(phi0, m) / np.sqrt(alpha)
    # Backward motion: d theta / d tau = -p_theta, so the ray approaches the plane iff u * p_theta < 0.
    toward = u0 * p_theta < 0.0
    tau_first = np.where(toward, f0, 2.0 * quarter - f0)
    nan = np.full_like(q, np.nan)
    return {
        "carter_q": q,
        "u_plus_sq": up2,
        "period": np.where(crosses, 2.0 * quarter, nan),
        "tau_first": np.where(crosses, tau_first, nan),
        "crosses": crosses,
    }


def scheduled_crossings_in_interval(
    tau_a: np.ndarray, tau_b: np.ndarray, tau_first: np.ndarray, period: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(n_first, count)`` of scheduled crossings with ``tau_a < tau_n <= tau_b`` (half-open)."""
    with np.errstate(all="ignore"):
        n_lo = np.floor((tau_a - tau_first) / period) + 1.0
        n_hi = np.floor((tau_b - tau_first) / period)
        n_lo = np.maximum(n_lo, 0.0)
        count = np.where(np.isfinite(period), np.maximum(n_hi - n_lo + 1.0, 0.0), 0.0)
    return np.where(np.isfinite(n_lo), n_lo, 0.0).astype(np.int64), count.astype(np.int64)


def _locate_mino_time(
    y: np.ndarray, f: np.ndarray, h: np.ndarray, tau_target: np.ndarray, tau_b: np.ndarray,
    spin: float, r_plus: float, max_iter: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Bracketed Newton for ``tau(s) = tau_target`` with ``s`` in ``[0, 1]`` (``tau`` is monotone in ``s``).

    Every trial state is a fresh DOP853 sub-step of length ``s h`` from the step start ``y``.
    Returns ``(s, state, derivative, converged, rhs_evals_per_row)``.
    """
    n = y.shape[0]
    tau_a = -y[:, _SIGMA]
    lo = np.zeros(n)
    hi = np.ones(n)
    with np.errstate(all="ignore"):
        s = np.clip((tau_target - tau_a) / (tau_b - tau_a), 0.0, 1.0)
    s = np.where(np.isfinite(s), s, 0.5)
    y_s = np.full_like(y, np.nan)
    f_s = np.full_like(y, np.nan)
    conv = np.zeros(n, dtype=bool)
    tol = 1e-12 * np.maximum(1.0, np.abs(tau_target))
    evals = 0
    for _ in range(max_iter):
        idx = np.flatnonzero(~conv)
        if idx.size == 0:
            break
        ys, fs, _ = _dop853_step(y[idx], f[idx], s[idx] * h[idx], spin, r_plus)
        evals += _N_STAGES
        y_s[idx], f_s[idx] = ys, fs
        val = -ys[:, _SIGMA] - tau_target[idx]
        der = -h[idx] * fs[:, _SIGMA]
        ok = np.abs(val) <= tol[idx]
        lo[idx] = np.where(val < 0.0, s[idx], lo[idx])
        hi[idx] = np.where(val > 0.0, s[idx], hi[idx])
        with np.errstate(all="ignore"):
            s_new = s[idx] - val / der
        outside = ~np.isfinite(s_new) | (s_new <= lo[idx]) | (s_new >= hi[idx])
        s_new = np.where(outside, 0.5 * (lo[idx] + hi[idx]), s_new)
        collapsed = (hi[idx] - lo[idx]) <= 4.0 * np.finfo(np.float64).eps
        conv[idx] = ok | collapsed
        s[idx] = np.where(conv[idx], s[idx], s_new)
    return s, y_s, f_s, conv, evals


def _refine_theta_root(
    y: np.ndarray, f: np.ndarray, h: np.ndarray, s0: np.ndarray, y0s: np.ndarray, f0s: np.ndarray,
    max_ds: np.ndarray, spin: float, r_plus: float, max_iter: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Newton on ``theta(s) = pi/2`` from the Mino-time estimate, restricted to ``|s - s0| <= max_ds``.

    ``max_ds`` corresponds to a quarter Mino period, inside which ``theta - pi/2`` is monotone with a
    single root, so the iteration cannot jump to a neighbouring crossing. Returns
    ``(s, state, converged, rhs_evals_per_row)``; leaving the window or exhausting iterations is
    reported as non-converged, never as a hit.
    """
    s = s0.copy()
    y_s = y0s.copy()
    f_s = f0s.copy()
    conv = np.abs(y_s[:, 2] - _HALF_PI) <= _THETA_ROOT_TOL
    failed = ~np.isfinite(y_s[:, 2])
    evals = 0
    for _ in range(max_iter):
        idx = np.flatnonzero(~conv & ~failed)
        if idx.size == 0:
            break
        val = y_s[idx, 2] - _HALF_PI
        with np.errstate(all="ignore"):
            s_new = s[idx] - val / (h[idx] * f_s[idx, 2])
        bad = (
            ~np.isfinite(s_new)
            | (np.abs(s_new - s0[idx]) > max_ds[idx])
            | (s_new <= 0.0)
            | (s_new > _MAX_PHASE_B_FRACTION)
        )
        failed[idx[bad]] = True
        good = idx[~bad]
        if good.size == 0:
            continue
        ys, fs, _ = _dop853_step(y[good], f[good], s_new[~bad] * h[good], spin, r_plus)
        evals += _N_STAGES
        s[good], y_s[good], f_s[good] = s_new[~bad], ys, fs
        conv[good] = np.abs(ys[:, 2] - _HALF_PI) <= _THETA_ROOT_TOL
    return s, y_s, conv & ~failed, evals


def trace_photons_batched(
    photons: Sequence[InitialPhoton],
    chi: float,
    r_in_rg: float,
    r_out_rg: float,
    config: GeodesicSolverConfig | None = None,
    *,
    deadline: float | None = None,
    localization_max_iter: int = 40,
    schedule_residual_tol_rad: float = 1e-7,
    fallback: bool = True,
) -> dict[str, np.ndarray]:
    """Trace many photons at once; returns flat per-photon arrays with ``DiskTransferMap`` field names.

    Extra diagnostic arrays: ``max_crossing_residual_rad`` (largest ``|theta(tau_n) - pi/2|`` seen),
    ``crossings_in_multi_crossing_steps`` (crossings found in steps holding 2+ scheduled crossings).
    ``deadline`` (``time.time()``) leaves still-active rays ``UNCOMPUTED`` once passed.
    """
    spin = validate_spin(chi)
    cfg = config if config is not None else GeodesicSolverConfig()
    settings = batched_intersection_settings(
        localization_max_iter=localization_max_iter,
        schedule_residual_tol_rad=schedule_residual_tol_rad,
        fallback=fallback,
    )
    if r_in_rg <= outer_horizon_radius(spin) or r_out_rg <= r_in_rg:
        raise ValueError(
            f"Disk radii must satisfy r_+(chi) < r_in_rg < r_out_rg, got ({r_in_rg!r}, {r_out_rg!r})."
        )
    if isinstance(localization_max_iter, bool) or not isinstance(localization_max_iter, int) or localization_max_iter < 1:
        raise ValueError("localization_max_iter must be a positive integer.")
    n = len(photons)
    out = {k: v.reshape((n,) + v.shape[2:]) for k, v in _empty_transfer_arrays(1, n).items()}
    out["max_crossing_residual_rad"] = np.zeros(n)
    out["crossings_in_multi_crossing_steps"] = np.zeros(n, dtype=np.int32)
    if n == 0:
        return out

    y0 = np.zeros((n, 9))
    y0[:, :8] = np.stack([ph.state_vector for ph in photons]).astype(np.float64)
    out["observer_momentum_covariant"][:] = y0[:, 4:8]
    r_plus = outer_horizon_radius(spin)
    r_capture = r_plus + cfg.horizon_buffer
    r_bg = cfg.background_radius
    span = cfg.max_affine_span
    rtol = cfg.rtol
    atol8 = cfg.resolved_atol()
    atol = np.append(atol8, atol8[2])
    if np.any(y0[:, 1] <= r_capture) or np.any(y0[:, 1] >= r_bg):
        raise ValueError("Observer radius must lie strictly between r_capture and background_radius.")
    if np.any((y0[:, 2] <= cfg.axis_buffer) | (y0[:, 2] >= math.pi - cfg.axis_buffer)):
        raise ValueError("Observer theta lies inside axis_buffer.")

    energy = -y0[:, 4]
    sched = polar_crossing_schedule(y0[:, 2], y0[:, 6], energy, y0[:, 7], spin)
    q0 = sched["carter_q"]
    period = sched["period"]
    tau_first = sched["tau_first"]
    grazing_ray = np.sqrt(np.maximum(q0, 0.0)) <= settings["grazing_ptheta_tol"]
    reaches_axis = sched["crosses"] & (sched["u_plus_sq"] >= math.cos(cfg.axis_buffer) ** 2)

    abs_h, norm_h, _ = _invariant_errors(y0, spin, q0, energy)
    out["sampled_max_abs_h_error"][:] = abs_h
    out["sampled_max_norm_h_error"][:] = norm_h
    out["sampled_max_scaled_q_error"][:] = 0.0
    out["prior_equatorial_crossings"][:] = 0

    status = out["status_codes"]
    coplanar = np.abs(y0[:, 2] - _HALF_PI) <= settings["coplanar_buffer_rad"]
    status[coplanar] = _CODE[DiskRayStatus.UNSUPPORTED_COORDINATE_BOUNDARY]
    needs_fallback = np.zeros(n, dtype=bool)
    unresolved = _CODE[DiskRayStatus.UNRESOLVED_CROSSING]
    uncomputed = _CODE[DiskRayStatus.UNCOMPUTED]

    y = y0.copy()
    f = _rhs(y, spin, r_plus)
    lam = np.zeros(n)
    h_abs = _initial_step(y, f, rtol, atol, span, cfg.max_step, spin, r_plus)
    nfev = np.full(n, 2, dtype=np.int64)
    rejected_before = np.zeros(n, dtype=bool)
    active = np.flatnonzero(~coplanar)

    def _flag_fallback(rows: np.ndarray) -> None:
        needs_fallback[rows] = True
        status[rows] = unresolved  # provisional; replaced by the fallback result if one succeeds

    def _record_invariants(rows: np.ndarray, states: np.ndarray) -> None:
        a_h, n_h, q_e = _invariant_errors(states, spin, q0[rows], energy[rows])
        out["sampled_max_abs_h_error"][rows] = np.maximum(out["sampled_max_abs_h_error"][rows], a_h)
        out["sampled_max_norm_h_error"][rows] = np.maximum(out["sampled_max_norm_h_error"][rows], n_h)
        out["sampled_max_scaled_q_error"][rows] = np.maximum(out["sampled_max_scaled_q_error"][rows], q_e)

    while active.size:
        if deadline is not None and time.time() >= deadline:
            break
        ia = active
        ya, fa_state, la = y[ia], f[ia], lam[ia]
        min_step = 10.0 * np.abs(np.nextafter(la, -np.inf) - la)
        ha = np.minimum(np.maximum(h_abs[ia], min_step), cfg.max_step)
        ha = np.minimum(ha, span - np.abs(la))
        step = -ha
        y_new, f_new, k = _dop853_step(ya, fa_state, step, spin, r_plus)
        nfev[ia] += _N_STAGES
        scale = atol + np.maximum(np.abs(ya), np.abs(y_new)) * rtol
        err = _error_norm(k, step, scale)
        accepted = err < 1.0
        with np.errstate(all="ignore"):
            raw_factor = _SAFETY * err**_ERROR_EXPONENT

        # Rejected rows: shrink step; fail once below the minimum step (as SciPy TOO_SMALL_STEP).
        rej = ia[~accepted]
        if rej.size:
            shrink = np.where(
                np.isfinite(raw_factor[~accepted]), np.maximum(_MIN_FACTOR, raw_factor[~accepted]), _MIN_FACTOR
            )
            h_abs[rej] = ha[~accepted] * shrink
            rejected_before[rej] = True
            too_small = h_abs[rej] < min_step[~accepted]
            if np.any(too_small):
                bad = rej[too_small]
                th_b = y[bad, 2]
                near = (th_b <= 2.0 * cfg.axis_buffer) | (th_b >= math.pi - 2.0 * cfg.axis_buffer) | (
                    y[bad, 1] <= r_capture + cfg.horizon_buffer
                )
                status[bad[near]] = _CODE[DiskRayStatus.UNSUPPORTED_COORDINATE_BOUNDARY]
                status[bad[~near]] = _CODE[DiskRayStatus.INTEGRATION_FAILURE]

        acc_local = np.flatnonzero(accepted)
        acc = ia[acc_local]
        if acc.size:
            grow = np.where(err[acc_local] == 0.0, _MAX_FACTOR, np.minimum(_MAX_FACTOR, raw_factor[acc_local]))
            grow = np.where(rejected_before[acc], np.minimum(1.0, grow), grow)
            h_abs[acc] = ha[acc_local] * grow
            rejected_before[acc] = False

            y_old = ya[acc_local]
            f_old = fa_state[acc_local]
            y_end = y_new[acc_local]
            h_acc = step[acc_local]
            tau_a = -y_old[:, _SIGMA]
            tau_b = -y_end[:, _SIGMA]
            n_lo, count = scheduled_crossings_in_interval(tau_a, tau_b, tau_first[acc], period[acc])

            # Independent parity check: an odd scheduled count must coincide with an endpoint sign change.
            f_a = y_old[:, 2] - _HALF_PI
            f_b = y_end[:, 2] - _HALF_PI
            sign_change = (f_a * f_b < 0.0) | ((f_b == 0.0) & (f_a != 0.0))
            parity_bad = ~grazing_ray[acc] & ((count % 2 == 1) != sign_change)

            # Polar coordinate boundary: rays whose turning angle lies inside axis_buffer enter the
            # unsupported zone near each turning time; crossings after that time are not reached.
            with np.errstate(all="ignore"):
                k_turn = np.floor((tau_a - (tau_first[acc] - 0.5 * period[acc])) / period[acc]) + 1.0
                tau_turn = tau_first[acc] - 0.5 * period[acc] + k_turn * period[acc]
            axis_in_step = reaches_axis[acc] & (tau_turn <= tau_b)

            done = np.zeros(acc.size, dtype=bool)  # hit, unresolved, or axis-terminated in this step
            if np.any(parity_bad):
                _flag_fallback(acc[parity_bad])
                done |= parity_bad
            multi = count >= 2
            for kk in range(int(count.max(initial=0))):
                sel = np.flatnonzero(~done & (count > kk))
                if sel.size == 0:
                    break
                tau_n = tau_first[acc[sel]] + (n_lo[sel] + kk) * period[acc[sel]]
                beyond_axis = axis_in_step[sel] & (tau_n >= tau_turn[sel])
                done[sel[beyond_axis]] = True  # terminated below at the axis, before this crossing
                sel = sel[~beyond_axis]
                tau_n = tau_n[~beyond_axis]
                if sel.size == 0:
                    continue
                rows = acc[sel]
                s_a, y_a, f_a_state, ok_a, ev_a = _locate_mino_time(
                    y_old[sel], f_old[sel], h_acc[sel], tau_n, tau_b[sel], spin, r_plus, localization_max_iter
                )
                nfev[rows] += ev_a
                residual = np.abs(y_a[:, 2] - _HALF_PI)
                out["max_crossing_residual_rad"][rows] = np.fmax(out["max_crossing_residual_rad"][rows], residual)
                graz = grazing_ray[rows]
                with np.errstate(all="ignore"):
                    max_ds = 0.25 * period[rows] / np.abs(h_acc[sel] * f_a_state[:, _SIGMA])
                s_b, y_b, ok_b, ev_b = _refine_theta_root(
                    y_old[sel], f_old[sel], h_acc[sel], s_a, y_a, f_a_state, max_ds, spin, r_plus,
                    localization_max_iter,
                )
                nfev[rows] += ev_b
                y_c = np.where(graz[:, None], y_a, y_b)
                s_c = np.where(graz, s_a, s_b)
                ok = ok_a & (graz | ok_b) & (graz | (residual <= schedule_residual_tol_rad))
                if np.any(~ok):
                    _flag_fallback(rows[~ok])
                    done[sel[~ok]] = True
                sel, rows, y_c, s_c, graz = sel[ok], rows[ok], y_c[ok], s_c[ok], graz[ok]
                if sel.size == 0:
                    continue
                out["crossings_in_multi_crossing_steps"][rows] += multi[sel].astype(np.int32)

                r_c = y_c[:, 1]
                physical = (r_c > r_capture) & (r_c < r_bg)  # single radial turning point => correct order
                on_disk = physical & (r_c >= r_in_rg) & (r_c <= r_out_rg)
                empty = physical & ~on_disk & ~graz
                out["prior_equatorial_crossings"][rows[empty]] += 1
                if not np.any(on_disk):
                    continue
                dl = np.flatnonzero(on_disk)
                hit_rows = rows[dl]
                yc = y_c[dl]
                p_hit = np.column_stack([y0[hit_rows, 4], yc[:, 5], yc[:, 6], y0[hit_rows, 7]])
                hit_state = np.column_stack([yc[:, 0], yc[:, 1], np.full(dl.size, _HALF_PI), yc[:, 3], p_hit])
                _record_invariants(hit_rows, hit_state)
                graze_hit = graz[dl]
                status[hit_rows[graze_hit]] = _CODE[DiskRayStatus.UNSUPPORTED_COORDINATE_BOUNDARY]
                real = ~graze_hit
                real_rows = hit_rows[real]
                status[real_rows] = _CODE[DiskRayStatus.DISK_HIT]
                out["hit_radius_rg"][real_rows] = yc[real, 1]
                out["hit_phi_rad"][real_rows] = yc[real, 3] % (2.0 * math.pi)
                out["emission_time_tg"][real_rows] = yc[real, 0]
                out["hit_affine_parameter"][real_rows] = lam[real_rows] + s_c[dl[real]] * h_acc[sel[dl[real]]]
                out["hit_momentum_covariant"][real_rows] = p_hit[real]
                out["surface_side_code"][real_rows] = np.where(yc[real, 6] < 0.0, 1, -1)
                done[sel[dl]] = True

            # Rows still open after crossings: axis termination from the schedule, else advance.
            finished_here = status[acc] != uncomputed
            axis_rows = acc[~finished_here & axis_in_step]
            status[axis_rows] = _CODE[DiskRayStatus.UNSUPPORTED_COORDINATE_BOUNDARY]
            go = np.flatnonzero((status[acc] == uncomputed))
            rows = acc[go]
            y[rows] = y_end[go]
            f[rows] = f_new[acc_local[go]]
            lam[rows] = lam[rows] + step[acc_local[go]]
            _record_invariants(rows, y[rows])
            r_now = y[rows, 1]
            th_now = y[rows, 2]
            captured = r_now <= r_capture
            escaped = ~captured & (r_now >= r_bg)
            axis = ~captured & ~escaped & ((th_now <= cfg.axis_buffer) | (th_now >= math.pi - cfg.axis_buffer))
            spent = ~captured & ~escaped & ~axis & (np.abs(lam[rows]) >= span * (1.0 - 1e-15))
            status[rows[captured]] = _CODE[DiskRayStatus.CAPTURED_NEAR_HORIZON]
            status[rows[escaped]] = _CODE[DiskRayStatus.ESCAPED_BACKGROUND]
            status[rows[axis]] = _CODE[DiskRayStatus.UNSUPPORTED_COORDINATE_BOUNDARY]
            status[rows[spent]] = _CODE[DiskRayStatus.BUDGET_EXHAUSTED]

        over_budget = ia[(status[ia] == uncomputed) & (nfev[ia] > cfg.max_rhs_evaluations)]
        status[over_budget] = _CODE[DiskRayStatus.BUDGET_EXHAUSTED]
        active = ia[status[ia] == uncomputed]

    out["rhs_evaluations"][:] = np.minimum(nfev, np.iinfo(np.int32).max)
    out["rhs_evaluations"][coplanar] = 0

    retry = np.flatnonzero(needs_fallback)
    if retry.size and settings["fallback"] is not None:
        strict = trace_photons_batched(
            [photons[i] for i in retry],
            spin,
            r_in_rg,
            r_out_rg,
            _fallback_config(cfg, settings["fallback"]),
            deadline=deadline,
            localization_max_iter=2 * localization_max_iter,
            schedule_residual_tol_rad=schedule_residual_tol_rad,
            fallback=False,
        )
        first_attempt_evals = out["rhs_evaluations"][retry].astype(np.int64)
        for name, arr in strict.items():
            out[name][retry] = arr
        out["rhs_evaluations"][retry] = np.minimum(
            first_attempt_evals + strict["rhs_evaluations"], np.iinfo(np.int32).max
        )
        out["fallback_used"][retry] = 1
    return out


def compute_disk_transfer_map_batched(
    camera: PinholeCamera,
    chi: float,
    r_in_rg: float,
    r_out_rg: float,
    solver_cfg: GeodesicSolverConfig | None = None,
    *,
    max_wall_seconds: float | None = None,
    chunk_rays: int = 16384,
    localization_max_iter: int = 40,
    schedule_residual_tol_rad: float = 1e-7,
    fallback: bool = True,
) -> DiskTransferMap:
    """Batched-engine equivalent of ``compute_disk_transfer_map`` (same cache format; engine and
    crossing controls recorded in metadata). Photons are created per chunk to bound memory."""
    spin = validate_spin(chi)
    cfg = solver_cfg if solver_cfg is not None else GeodesicSolverConfig()
    if isinstance(chunk_rays, bool) or not isinstance(chunk_rays, int) or chunk_rays < 1:
        raise ValueError(f"chunk_rays must be a positive integer, got {chunk_rays!r}.")
    frame = camera.build_frame(spin)
    h, w = camera.height, camera.width
    t_start = time.perf_counter()
    deadline = None if max_wall_seconds is None else time.time() + max_wall_seconds
    flat = {k: v.reshape((h * w,) + v.shape[2:]) for k, v in _empty_transfer_arrays(h, w).items()}
    for start in range(0, h * w, chunk_rays):
        idx = range(start, min(start + chunk_rays, h * w))
        photons = [initialize_camera_photon(frame, camera.pixel_viewing_direction(i // w, i % w)) for i in idx]
        part = trace_photons_batched(
            photons, spin, r_in_rg, r_out_rg, cfg, deadline=deadline,
            localization_max_iter=localization_max_iter,
            schedule_residual_tol_rad=schedule_residual_tol_rad, fallback=fallback,
        )
        for name in _TRANSFER_ARRAY_FIELDS:
            flat[name][start : start + len(photons)] = part[name]
    arrays: dict[str, Any] = {k: v.reshape((h, w) + v.shape[1:]) for k, v in flat.items()}
    uncomputed = DISK_STATUS_TO_CODE[DiskRayStatus.UNCOMPUTED]
    meta = _build_transfer_metadata(
        camera=camera,
        frame=frame,
        chi=spin,
        r_in_rg=r_in_rg,
        r_out_rg=r_out_rg,
        solver_cfg=cfg,
        completed=not bool(np.any(arrays["status_codes"] == uncomputed)),
        elapsed_seconds=time.perf_counter() - t_start,
        total_rhs_evaluations=int(np.sum(arrays["rhs_evaluations"], dtype=np.int64)),
        engine=BATCHED_ENGINE_NAME,
        intersection=batched_intersection_settings(
            localization_max_iter=localization_max_iter,
            schedule_residual_tol_rad=schedule_residual_tol_rad,
            fallback=fallback,
        ),
    )
    return DiskTransferMap(metadata=meta, **arrays)
