"""Batched (array-vectorized) DOP853 thin-disk ray tracer: a fast twin of the scalar reference.

``transfer.trace_ray_with_thin_disk`` remains the trusted reference. This engine uses the same
Hamiltonian equations (``_inverse_and_partials_scalar`` evaluated element-wise on arrays), the
same SciPy DOP853 Butcher tableau, error norm and step-size controller, the same termination
thresholds, and the same opaque first-hit rule, but advances many rays per NumPy operation so
per-step Python overhead is shared across rays.

Differences from the reference (agreement is measured and tested, never assumed):
- Equatorial crossings are detected by a sign change of ``theta - pi/2`` between the two ends of
  each accepted step, then localized by bracketed Newton iteration where every trial point is a
  fresh DOP853 sub-step from the start of that step (no interpolation). Two crossings inside one
  accepted step would be missed (the reference scans 8 dense-output sub-nodes per step).
- A ray stops at its first opaque disk hit; the reference integrates to a boundary first.
- Turning-point radii are not recorded (the transfer map does not store them).
"""

from __future__ import annotations

import math
import time
from typing import Any, Sequence

import numpy as np

# shortcut: private SciPy module holding the DOP853 tableau (SciPy pinned in requirements.txt);
# vendor the coefficients if a SciPy upgrade moves it.
from scipy.integrate._ivp import dop853_coefficients as _dc

from beyond_the_event_horizon.geodesics import GeodesicSolverConfig, _inverse_and_partials_scalar
from beyond_the_event_horizon.kerr import outer_horizon_radius, validate_spin
from beyond_the_event_horizon.observer import InitialPhoton, PinholeCamera, initialize_camera_photon
from beyond_the_event_horizon.transfer import (
    DISK_STATUS_TO_CODE,
    DiskRayStatus,
    DiskTransferMap,
    _build_transfer_metadata,
    _empty_transfer_arrays,
)

BATCHED_ENGINE_NAME: str = "batched_numpy_dop853_newton_crossings"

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


def _rhs(y: np.ndarray, spin: float, r_plus: float) -> np.ndarray:
    """Hamiltonian equations for ``(n, 8)`` states; NaN rows outside the exterior domain (as the reference)."""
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


def _localize_crossings(
    y: np.ndarray, f: np.ndarray, h: np.ndarray, fa: np.ndarray, fb: np.ndarray,
    spin: float, r_plus: float, max_iter: int = 40,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Find step fraction ``s`` in ``(0, 1]`` with ``theta(lambda + s h) = pi/2`` for each row.

    Bracketed Newton: every trial state is a fresh DOP853 sub-step of length ``s h`` from the
    step start ``y``; Newton uses ``d theta / ds = h g^{theta theta} p_theta`` at the trial
    state; steps leaving the bracket fall back to bisection. Returns the crossing states, the
    fractions, and the number of RHS evaluations spent per row.
    """
    n = y.shape[0]
    lo = np.zeros(n)
    hi = np.ones(n)
    f_lo = fa.copy()
    s = np.where(fb == 0.0, 1.0, fa / (fa - fb))
    y_s = np.empty_like(y)
    done = np.zeros(n, dtype=bool)
    evals = 0
    for _ in range(max_iter):
        idx = np.flatnonzero(~done)
        if idx.size == 0:
            break
        ys, fs, _ = _dop853_step(y[idx], f[idx], s[idx] * h[idx], spin, r_plus)
        evals += _N_STAGES
        y_s[idx] = ys
        g_val = ys[:, 2] - _HALF_PI
        dg_ds = h[idx] * fs[:, 2]
        conv = (g_val == 0.0) | (np.abs(g_val) <= 4.0 * np.finfo(np.float64).eps)
        same_as_lo = np.sign(g_val) == np.sign(f_lo[idx])
        lo[idx] = np.where(same_as_lo, s[idx], lo[idx])
        f_lo[idx] = np.where(same_as_lo, g_val, f_lo[idx])
        hi[idx] = np.where(same_as_lo, hi[idx], s[idx])
        with np.errstate(all="ignore"):
            s_new = s[idx] - g_val / dg_ds
        outside = ~np.isfinite(s_new) | (s_new <= lo[idx]) | (s_new >= hi[idx])
        s_new = np.where(outside, 0.5 * (lo[idx] + hi[idx]), s_new)
        tiny = np.abs(s_new - s[idx]) * np.abs(h[idx]) <= 1e-14 * np.maximum(1.0, np.abs(h[idx]))
        done[idx] = conv | tiny
        s[idx] = np.where(done[idx], s[idx], s_new)  # finished rows keep the s that y_s was evaluated at
    remaining = np.flatnonzero(~done)
    if remaining.size:  # final evaluation at the last bracketed estimate
        ys, _, _ = _dop853_step(y[remaining], f[remaining], s[remaining] * h[remaining], spin, r_plus)
        evals += _N_STAGES
        y_s[remaining] = ys
    return y_s, s, evals


def trace_photons_batched(
    photons: Sequence[InitialPhoton],
    chi: float,
    r_in_rg: float,
    r_out_rg: float,
    config: GeodesicSolverConfig | None = None,
    *,
    coplanar_buffer_rad: float = 1e-8,
    grazing_ptheta_tol: float = 1e-12,
    deadline: float | None = None,
) -> dict[str, np.ndarray]:
    """Trace many photons at once; returns flat per-photon arrays with ``DiskTransferMap`` field names.

    ``deadline`` (``time.time()``) leaves still-active rays ``UNCOMPUTED`` once passed.
    """
    spin = validate_spin(chi)
    cfg = config if config is not None else GeodesicSolverConfig()
    if r_in_rg <= outer_horizon_radius(spin) or r_out_rg <= r_in_rg:
        raise ValueError(
            f"Disk radii must satisfy r_+(chi) < r_in_rg < r_out_rg, got ({r_in_rg!r}, {r_out_rg!r})."
        )
    n = len(photons)
    out = {k: v.reshape((n,) + v.shape[2:]) for k, v in _empty_transfer_arrays(1, n).items()}
    if n == 0:
        return out

    y0 = np.stack([ph.state_vector for ph in photons]).astype(np.float64)
    out["observer_momentum_covariant"][:] = y0[:, 4:]
    r_plus = outer_horizon_radius(spin)
    r_capture = r_plus + cfg.horizon_buffer
    r_bg = cfg.background_radius
    span = cfg.max_affine_span
    rtol = cfg.rtol
    atol = cfg.resolved_atol()
    if np.any(y0[:, 1] <= r_capture) or np.any(y0[:, 1] >= r_bg):
        raise ValueError("Observer radius must lie strictly between r_capture and background_radius.")
    if np.any((y0[:, 2] <= cfg.axis_buffer) | (y0[:, 2] >= math.pi - cfg.axis_buffer)):
        raise ValueError("Observer theta lies inside axis_buffer.")

    energy = -y0[:, 4]
    lz = y0[:, 7]
    cos0 = np.cos(y0[:, 2])
    sin0 = np.sin(y0[:, 2])
    q0 = y0[:, 6] ** 2 + cos0 * cos0 * (lz * lz / (sin0 * sin0) - spin * spin * energy * energy)
    abs_h, norm_h, _ = _invariant_errors(y0, spin, q0, energy)
    out["sampled_max_abs_h_error"][:] = abs_h
    out["sampled_max_norm_h_error"][:] = norm_h
    out["sampled_max_scaled_q_error"][:] = 0.0
    out["prior_equatorial_crossings"][:] = 0

    status = out["status_codes"]
    coplanar = np.abs(y0[:, 2] - _HALF_PI) <= coplanar_buffer_rad
    status[coplanar] = _CODE[DiskRayStatus.UNSUPPORTED_COORDINATE_BOUNDARY]

    y = y0.copy()
    f = _rhs(y, spin, r_plus)
    lam = np.zeros(n)
    h_abs = _initial_step(y, f, rtol, atol, span, cfg.max_step, spin, r_plus)
    nfev = np.full(n, 2, dtype=np.int64)
    rejected_before = np.zeros(n, dtype=bool)
    active = np.flatnonzero(~coplanar)

    def _finish(idx: np.ndarray, code: int) -> None:
        status[idx] = code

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
            shrink = np.where(np.isfinite(raw_factor[~accepted]), np.maximum(_MIN_FACTOR, raw_factor[~accepted]), _MIN_FACTOR)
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

        # Accepted rows: grow step, then look for an equatorial crossing inside the step.
        acc_local = np.flatnonzero(accepted)
        acc = ia[acc_local]
        if acc.size:
            grow = np.where(err[acc_local] == 0.0, _MAX_FACTOR, np.minimum(_MAX_FACTOR, raw_factor[acc_local]))
            grow = np.where(rejected_before[acc], np.minimum(1.0, grow), grow)
            h_abs[acc] = ha[acc_local] * grow
            rejected_before[acc] = False

            y_old = ya[acc_local]
            y_end = y_new[acc_local]
            f_a = y_old[:, 2] - _HALF_PI
            f_b = y_end[:, 2] - _HALF_PI
            crossing = (f_a * f_b < 0.0) | ((f_b == 0.0) & (f_a != 0.0))
            hit_rows = np.zeros(acc.size, dtype=bool)
            if np.any(crossing):
                cl = np.flatnonzero(crossing)
                y_c, s_c, ev = _localize_crossings(
                    y_old[cl], fa_state[acc_local[cl]], step[acc_local[cl]], f_a[cl], f_b[cl], spin, r_plus
                )
                nfev[acc[cl]] += ev
                r_c = y_c[:, 1]
                p_th_c = y_c[:, 6]
                physical = (r_c > r_capture) & (r_c < r_bg)
                on_disk = physical & (r_c >= r_in_rg) & (r_c <= r_out_rg)
                grazing = np.abs(p_th_c) <= grazing_ptheta_tol
                empty = physical & ~on_disk & ~grazing
                out["prior_equatorial_crossings"][acc[cl[empty]]] += 1

                if np.any(on_disk):
                    dl = np.flatnonzero(on_disk)
                    rows = acc[cl[dl]]
                    yc = y_c[dl]
                    p_hit = np.column_stack([y0[rows, 4], yc[:, 5], yc[:, 6], y0[rows, 7]])
                    hit_state = np.column_stack([yc[:, 0], yc[:, 1], np.full(dl.size, _HALF_PI), yc[:, 3], p_hit])
                    a_h, n_h, q_e = _invariant_errors(hit_state, spin, q0[rows], energy[rows])
                    out["sampled_max_abs_h_error"][rows] = np.maximum(out["sampled_max_abs_h_error"][rows], a_h)
                    out["sampled_max_norm_h_error"][rows] = np.maximum(out["sampled_max_norm_h_error"][rows], n_h)
                    out["sampled_max_scaled_q_error"][rows] = np.maximum(out["sampled_max_scaled_q_error"][rows], q_e)
                    graze_hit = grazing[dl]
                    real = rows[~graze_hit]
                    _finish(rows[graze_hit], _CODE[DiskRayStatus.UNSUPPORTED_COORDINATE_BOUNDARY])
                    _finish(real, _CODE[DiskRayStatus.DISK_HIT])
                    yc_r = yc[~graze_hit]
                    out["hit_radius_rg"][real] = yc_r[:, 1]
                    out["hit_phi_rad"][real] = yc_r[:, 3] % (2.0 * math.pi)
                    out["emission_time_tg"][real] = yc_r[:, 0]
                    real_local = acc_local[cl[dl[~graze_hit]]]
                    out["hit_affine_parameter"][real] = lam[real] + s_c[dl[~graze_hit]] * step[real_local]
                    out["hit_momentum_covariant"][real] = p_hit[~graze_hit]
                    out["surface_side_code"][real] = np.where(yc_r[:, 6] < 0.0, 1, -1)
                    hit_rows[cl[dl]] = True

            # Non-hit accepted rows: advance, update invariant maxima, classify boundaries.
            go = np.flatnonzero(~hit_rows)
            rows = acc[go]
            y[rows] = y_end[go]
            f[rows] = f_new[acc_local[go]]
            lam[rows] = lam[rows] + step[acc_local[go]]
            a_h, n_h, q_e = _invariant_errors(y[rows], spin, q0[rows], energy[rows])
            out["sampled_max_abs_h_error"][rows] = np.maximum(out["sampled_max_abs_h_error"][rows], a_h)
            out["sampled_max_norm_h_error"][rows] = np.maximum(out["sampled_max_norm_h_error"][rows], n_h)
            out["sampled_max_scaled_q_error"][rows] = np.maximum(out["sampled_max_scaled_q_error"][rows], q_e)
            r_now = y[rows, 1]
            th_now = y[rows, 2]
            captured = r_now <= r_capture
            escaped = ~captured & (r_now >= r_bg)
            axis = ~captured & ~escaped & ((th_now <= cfg.axis_buffer) | (th_now >= math.pi - cfg.axis_buffer))
            spent = ~captured & ~escaped & ~axis & (np.abs(lam[rows]) >= span * (1.0 - 1e-15))
            _finish(rows[captured], _CODE[DiskRayStatus.CAPTURED_NEAR_HORIZON])
            _finish(rows[escaped], _CODE[DiskRayStatus.ESCAPED_BACKGROUND])
            _finish(rows[axis], _CODE[DiskRayStatus.UNSUPPORTED_COORDINATE_BOUNDARY])
            _finish(rows[spent], _CODE[DiskRayStatus.BUDGET_EXHAUSTED])

        uncomputed = _CODE[DiskRayStatus.UNCOMPUTED]
        over_budget = ia[(status[ia] == uncomputed) & (nfev[ia] > cfg.max_rhs_evaluations)]
        _finish(over_budget, _CODE[DiskRayStatus.BUDGET_EXHAUSTED])
        active = ia[status[ia] == uncomputed]

    out["rhs_evaluations"][:] = np.minimum(nfev, np.iinfo(np.int32).max)
    out["rhs_evaluations"][coplanar] = 0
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
) -> DiskTransferMap:
    """Batched-engine equivalent of ``compute_disk_transfer_map`` (same cache format, ``engine`` recorded)."""
    spin = validate_spin(chi)
    cfg = solver_cfg if solver_cfg is not None else GeodesicSolverConfig()
    if isinstance(chunk_rays, bool) or not isinstance(chunk_rays, int) or chunk_rays < 1:
        raise ValueError(f"chunk_rays must be a positive integer, got {chunk_rays!r}.")
    frame = camera.build_frame(spin)
    h, w = camera.height, camera.width
    t_start = time.perf_counter()
    deadline = None if max_wall_seconds is None else time.time() + max_wall_seconds
    photons = [
        initialize_camera_photon(frame, camera.pixel_viewing_direction(row, col))
        for row in range(h)
        for col in range(w)
    ]
    flat = {k: v.reshape((h * w,) + v.shape[2:]) for k, v in _empty_transfer_arrays(h, w).items()}
    for start in range(0, len(photons), chunk_rays):
        part = trace_photons_batched(
            photons[start : start + chunk_rays], spin, r_in_rg, r_out_rg, cfg, deadline=deadline
        )
        for name, arr in part.items():
            flat[name][start : start + arr.shape[0]] = arr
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
    )
    return DiskTransferMap(metadata=meta, **arrays)
