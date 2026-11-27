"""Selective adaptive rendering that traces only the rays it reports.

Algorithm (deterministic, fixed sub-pixel lattice per pixel):
1. Pilot: one traced ray at each pixel center.
2. Corner probes: one traced ray at every pixel corner (shared by up to 4 pixels). They sample
   between pilot points so a narrow feature lying between pixel centers can still trigger
   refinement; they are used for detection only and never enter pixel averages.
3. Flagging: a pixel is refined if its pilot ray or any 8-neighbour pilot ray, or any of its 4
   corner probes, differs in outcome / disk face / prior-crossing count, exceeds the relative
   radiance-contrast threshold, or is invalid (failed, unresolved, boundary, budget).
4. Refinement: flagged pixels trace an ``m x m`` stratified sub-pixel lattice (``m`` odd), whose
   center sample is the already-traced pilot ray, so only ``m^2 - 1`` new rays per pixel are traced.
5. Assembly: refined pixel radiance = equal-weight mean (weight ``1/m^2``) of its ``m^2`` linear
   ``I_bol,obs`` samples; unrefined pixel = its pilot sample (weight 1). A pixel containing any
   invalid sample is marked invalid with NaN radiance instead of averaging the valid subset.

Finite-sampling limits: a feature narrower than the probe/pilot spacing (half a pixel along each
axis) can still escape detection, and unflagged pixels keep a single sample.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time
from typing import Any

import numpy as np

from beyond_the_event_horizon.batch import (
    BATCHED_ENGINE_NAME,
    batched_intersection_settings,
    trace_photons_batched,
)
from beyond_the_event_horizon.disk import ThinDiskModel
from beyond_the_event_horizon.geodesics import GeodesicSolverConfig
from beyond_the_event_horizon.observer import PinholeCamera, initialize_camera_photon
from beyond_the_event_horizon.sampling import VALID_STATUS_CODES
from beyond_the_event_horizon.transfer import (
    DISK_STATUS_TO_CODE,
    DiskRayStatus,
    evaluate_emission_for_rays,
)

HIT = DISK_STATUS_TO_CODE[DiskRayStatus.DISK_HIT]
UNRESOLVED = DISK_STATUS_TO_CODE[DiskRayStatus.UNRESOLVED_CROSSING]
UNCOMPUTED = DISK_STATUS_TO_CODE[DiskRayStatus.UNCOMPUTED]


@dataclass(frozen=True)
class AdaptiveSamplingSettings:
    """Sampling controls (all recorded in reports)."""

    refine_factor: int = 3
    corner_probes: bool = True
    rel_contrast: float = 0.25
    chunk_rays: int = 8192
    max_rays: int | None = None
    max_wall_seconds: float | None = None

    def __post_init__(self) -> None:
        m = self.refine_factor
        if isinstance(m, bool) or not isinstance(m, int) or m < 3 or m % 2 == 0:
            raise ValueError("refine_factor must be an odd integer >= 3 (so the pixel center is a lattice point).")
        if not (0.0 < self.rel_contrast < 1.0):
            raise ValueError("rel_contrast must lie in (0, 1).")
        if isinstance(self.chunk_rays, bool) or not isinstance(self.chunk_rays, int) or self.chunk_rays < 1:
            raise ValueError("chunk_rays must be a positive integer.")


@dataclass
class AdaptiveRender:
    """Result arrays (``(H, W)``) and execution accounting of one adaptive render."""

    radiance: np.ndarray  # linear I_bol,obs pixel average [W m^-2 sr^-1]; NaN where invalid/uncomputed
    sample_count: np.ndarray  # samples averaged per pixel
    refined: np.ndarray  # pixel refined with the m x m lattice
    invalid: np.ndarray  # pixel contains >= 1 invalid sample (radiance NaN)
    incomplete: np.ndarray  # pixel flagged but not refined (limit reached) or pilot not traced
    center_status: np.ndarray
    hit_samples: np.ndarray
    south_face_samples: np.ndarray
    prior_crossing_samples: np.ndarray  # samples whose hit followed >= 1 empty crossing
    max_prior_crossings: np.ndarray
    unresolved_samples: np.ndarray
    fallback_samples: np.ndarray
    completed: bool
    work: dict[str, Any]
    timings_seconds: dict[str, float]
    settings: dict[str, Any]


def _sky_directions(camera: PinholeCamera, px: np.ndarray, py: np.ndarray) -> list[np.ndarray]:
    """Viewing directions at continuous pixel coordinates (``px`` along width, ``py`` along height)."""
    x_cam = (2.0 * px / camera.width - 1.0) * camera.tan_half_hfov
    y_cam = (1.0 - 2.0 * py / camera.height) * camera.tan_half_vfov
    return [camera.direction_from_tangent(float(x), float(y)) for x, y in zip(x_cam, y_cam)]


class _Tracer:
    """Traces pixel-coordinate samples in bounded batches and accounts for work and time."""

    def __init__(self, camera: PinholeCamera, chi: float, disk: ThinDiskModel, cfg: GeodesicSolverConfig,
                 s: AdaptiveSamplingSettings, deadline: float | None) -> None:
        self.camera, self.chi, self.disk, self.cfg, self.s, self.deadline = camera, chi, disk, cfg, s, deadline
        self.frame = camera.build_frame(chi)
        self.r_in = float(disk.r_in_rg)  # type: ignore[arg-type]
        self.rays = 0
        self.rhs = 0
        self.fallback_rays = 0
        self.t_init = self.t_trace = self.t_emit = 0.0

    def budget_left(self) -> int | None:
        return None if self.s.max_rays is None else max(self.s.max_rays - self.rays, 0)

    def trace(self, px: np.ndarray, py: np.ndarray) -> dict[str, np.ndarray]:
        n = px.size
        res: dict[str, np.ndarray] = {
            "status": np.full(n, UNCOMPUTED, dtype=np.uint8),
            "radiance": np.full(n, np.nan),
            "side": np.zeros(n, dtype=np.int8),
            "prior": np.full(n, -1, dtype=np.int32),
            "fallback": np.zeros(n, dtype=np.uint8),
        }
        for start in range(0, n, self.s.chunk_rays):
            stop = min(start + self.s.chunk_rays, n)
            left = self.budget_left()
            if (self.deadline is not None and time.time() >= self.deadline) or left == 0:
                break
            if left is not None:
                stop = min(stop, start + left)
            t0 = time.perf_counter()
            photons = [initialize_camera_photon(self.frame, d) for d in _sky_directions(self.camera, px[start:stop], py[start:stop])]
            t1 = time.perf_counter()
            out = trace_photons_batched(photons, self.chi, self.r_in, self.disk.r_out_rg, self.cfg, deadline=self.deadline)
            t2 = time.perf_counter()
            ev = evaluate_emission_for_rays(
                out["status_codes"], out["hit_radius_rg"], out["observer_momentum_covariant"],
                out["hit_momentum_covariant"], self.frame.four_velocity, self.disk,
            )
            t3 = time.perf_counter()
            self.t_init += t1 - t0
            self.t_trace += t2 - t1
            self.t_emit += t3 - t2
            sl = slice(start, stop)
            res["status"][sl] = out["status_codes"]
            res["radiance"][sl] = ev.observed_bolometric_intensity_w_m2_sr
            res["side"][sl] = np.where(out["status_codes"] == HIT, out["surface_side_code"], 0)
            res["prior"][sl] = np.where(out["status_codes"] == HIT, out["prior_equatorial_crossings"], -1)
            res["fallback"][sl] = out["fallback_used"]
            self.rays += stop - start
            self.rhs += int(out["rhs_evaluations"].sum())
            self.fallback_rays += int(out["fallback_used"].sum())
        return res


def _differs(sig_a: tuple[np.ndarray, ...], rad_a: np.ndarray, sig_b: tuple[np.ndarray, ...], rad_b: np.ndarray,
             rel: float) -> np.ndarray:
    """Element-wise: outcome/face/prior signatures differ, either side invalid, or radiance contrast exceeds ``rel``."""
    sig = np.zeros(rad_a.shape, dtype=bool)
    for a, b in zip(sig_a, sig_b):
        sig |= a != b
    with np.errstate(invalid="ignore"):
        contrast = np.abs(rad_a - rad_b) > rel * np.fmax(rad_a, rad_b)
    invalid = ~np.isin(sig_a[0], VALID_STATUS_CODES) | ~np.isin(sig_b[0], VALID_STATUS_CODES)
    return sig | contrast | invalid


def render_adaptive(
    camera: PinholeCamera,
    chi: float,
    disk: ThinDiskModel,
    solver_cfg: GeodesicSolverConfig | None = None,
    settings: AdaptiveSamplingSettings | None = None,
) -> AdaptiveRender:
    """Render ``camera`` with real selective refinement (see module docstring)."""
    cfg = solver_cfg if solver_cfg is not None else GeodesicSolverConfig()
    s = settings if settings is not None else AdaptiveSamplingSettings()
    if not math.isclose(chi, disk.chi, rel_tol=0.0, abs_tol=1e-14):
        raise ValueError("Spin chi must match the disk model spin.")
    h, w, m = camera.height, camera.width, s.refine_factor
    t_start = time.perf_counter()
    deadline = None if s.max_wall_seconds is None else time.time() + s.max_wall_seconds
    tracer = _Tracer(camera, chi, disk, cfg, s, deadline)

    # 1. Pilot rays at pixel centers.
    rows, cols = np.mgrid[0:h, 0:w]
    pilot = tracer.trace(cols.ravel() + 0.5, rows.ravel() + 0.5)
    pilot_rays = tracer.rays
    c_status = pilot["status"].reshape(h, w)
    c_rad = pilot["radiance"].reshape(h, w)
    c_sig = (c_status, pilot["side"].reshape(h, w), pilot["prior"].reshape(h, w))

    # 2. Corner probes (traced first; flagging time below excludes tracing).
    probe_rays = 0
    if s.corner_probes:
        crow, ccol = np.mgrid[0 : h + 1, 0 : w + 1]
        before = tracer.rays
        probe = tracer.trace(ccol.ravel().astype(float), crow.ravel().astype(float))
        probe_rays = tracer.rays - before
    t_flag0 = time.perf_counter()
    flag = ~np.isin(c_status, VALID_STATUS_CODES)
    if s.corner_probes:
        p_sig = tuple(a.reshape(h + 1, w + 1) for a in (probe["status"], probe["side"], probe["prior"]))
        p_rad = probe["radiance"].reshape(h + 1, w + 1)
        for dy in (0, 1):
            for dx in (0, 1):  # corner (r+dy, c+dx) of pixel (r, c)
                corner_sig = tuple(a[dy : dy + h, dx : dx + w] for a in p_sig)
                flag |= _differs(c_sig, c_rad, corner_sig, p_rad[dy : dy + h, dx : dx + w], s.rel_contrast)

    # 3. Neighbour comparison of pilot rays.
    pad_sig = tuple(np.pad(a, 1, mode="edge") for a in c_sig)
    pad_rad = np.pad(c_rad, 1, mode="edge")
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            nb_sig = tuple(a[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w] for a in pad_sig)
            flag |= _differs(c_sig, c_rad, nb_sig, pad_rad[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w], s.rel_contrast)
    flag &= c_status != UNCOMPUTED  # pixels whose pilot was never traced are reported incomplete instead
    t_flag = time.perf_counter() - t_flag0

    # 4. Refinement lattice (m x m sub-cell centers; the center index (m-1)/2 is the pilot ray).
    sub = (np.arange(m) + 0.5) / m
    si, sj = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
    keep = ~((si == (m - 1) // 2) & (sj == (m - 1) // 2))
    fy, fx = sub[si[keep]], sub[sj[keep]]
    fr, fc = np.nonzero(flag)
    before = tracer.rays
    ref = tracer.trace((fc[:, None] + fx[None, :]).ravel(), (fr[:, None] + fy[None, :]).ravel())
    refine_rays = tracer.rays - before

    # 5. Assembly (linear radiance averaged before any display mapping).
    t_asm0 = time.perf_counter()
    k = m * m - 1
    r_status = ref["status"].reshape(fr.size, k)
    r_rad = ref["radiance"].reshape(fr.size, k)
    refined_ok = np.all(r_status != UNCOMPUTED, axis=1)
    radiance = c_rad.copy()
    sample_count = np.where(c_status != UNCOMPUTED, 1, 0)
    refined = np.zeros((h, w), dtype=bool)
    incomplete = (c_status == UNCOMPUTED).copy()
    incomplete[fr[~refined_ok], fc[~refined_ok]] = True
    rr, cc = fr[refined_ok], fc[refined_ok]
    all_status = np.column_stack([c_status[rr, cc], r_status[refined_ok]])
    all_rad = np.column_stack([c_rad[rr, cc], r_rad[refined_ok]])
    all_side = np.column_stack([c_sig[1][rr, cc], ref["side"].reshape(fr.size, k)[refined_ok]])
    all_prior = np.column_stack([c_sig[2][rr, cc], ref["prior"].reshape(fr.size, k)[refined_ok]])
    all_fb = np.column_stack([pilot["fallback"].reshape(h, w)[rr, cc], ref["fallback"].reshape(fr.size, k)[refined_ok]])
    radiance[rr, cc] = all_rad.mean(axis=1)  # NaN propagates if any sample is invalid
    sample_count[rr, cc] = m * m
    refined[rr, cc] = True

    def per_pixel(single: np.ndarray, lattice: np.ndarray, reduce: Any) -> np.ndarray:
        outp = single.astype(np.int32).copy()
        outp[rr, cc] = reduce(lattice)
        return outp

    hit_samples = per_pixel(c_status == HIT, all_status == HIT, lambda a: a.sum(axis=1))
    south = per_pixel(c_sig[1] < 0, all_side < 0, lambda a: a.sum(axis=1))
    prior_s = per_pixel(c_sig[2] > 0, all_prior > 0, lambda a: a.sum(axis=1))
    max_prior = per_pixel(c_sig[2], all_prior, lambda a: a.max(axis=1))
    unresolved = per_pixel(c_status == UNRESOLVED, all_status == UNRESOLVED, lambda a: a.sum(axis=1))
    fallback = per_pixel(pilot["fallback"].reshape(h, w), all_fb, lambda a: a.sum(axis=1))
    invalid_single = ~np.isin(c_status, VALID_STATUS_CODES) & (c_status != UNCOMPUTED)
    invalid = invalid_single.copy()
    invalid[rr, cc] = ~np.all(np.isin(all_status, VALID_STATUS_CODES), axis=1)
    radiance[invalid | (c_status == UNCOMPUTED)] = np.nan
    t_asm = time.perf_counter() - t_asm0
    total = time.perf_counter() - t_start

    return AdaptiveRender(
        radiance=radiance,
        sample_count=sample_count.astype(np.int32),
        refined=refined,
        invalid=invalid,
        incomplete=incomplete,
        center_status=c_status,
        hit_samples=hit_samples,
        south_face_samples=south,
        prior_crossing_samples=prior_s,
        max_prior_crossings=max_prior,
        unresolved_samples=unresolved,
        fallback_samples=fallback,
        completed=not bool(incomplete.any()),
        work={
            "pilot_rays": int(pilot_rays),
            "probe_rays": int(probe_rays),
            "refinement_rays": int(refine_rays),
            "total_rays_traced": int(tracer.rays),
            "fallback_retraced_rays": int(tracer.fallback_rays),
            "total_rhs_evaluations_incl_fallback": int(tracer.rhs),
            "flagged_pixels": int(flag.sum()),
            "refined_pixels": int(refined.sum()),
            "rays_per_pixel": tracer.rays / float(h * w),
        },
        timings_seconds={
            "photon_initialization": tracer.t_init,
            "tracing_incl_fallback": tracer.t_trace,
            "emission_evaluation": tracer.t_emit,
            "refinement_flagging": t_flag,
            "sample_assembly": t_asm,
            "total": total,
        },
        settings={
            "sampling": asdict(s),
            "weights": "unrefined: pilot sample weight 1; refined: equal weight 1/m^2 over the m x m lattice (pilot = center)",
            "engine": BATCHED_ENGINE_NAME,
            "intersection": batched_intersection_settings(),
        },
    )


def radiance_to_display_rgb(
    radiance: np.ndarray, invalid: np.ndarray, incomplete: np.ndarray, *, gamma: float = 2.2
) -> tuple[np.ndarray, dict[str, Any]]:
    """Neutral grayscale display of linear radiance (peak-normalized power law, no tint or effects).

    Invalid pixels are red ``(230, 30, 50)`` and incomplete pixels magenta ``(180, 0, 200)`` so
    they never look like dark sky.
    """
    finite = radiance[np.isfinite(radiance) & (radiance > 0)]
    peak = float(finite.max()) if finite.size else 1.0
    norm = np.clip(np.nan_to_num(radiance, nan=0.0) / peak, 0.0, 1.0)
    gray = np.round(255.0 * norm ** (1.0 / gamma)).astype(np.uint8)
    rgb = np.repeat(gray[:, :, None], 3, axis=2)
    rgb[invalid] = (230, 30, 50)
    rgb[incomplete] = (180, 0, 200)
    return rgb, {
        "mapping": "round(255 * clip(I / I_peak, 0, 1) ** (1 / gamma)) per channel (grayscale)",
        "peak_radiance_w_m2_sr": peak,
        "gamma": gamma,
        "invalid_rgb": [230, 30, 50],
        "incomplete_rgb": [180, 0, 200],
        "note": "Bolometric brightness diagnostic, not a visible-light color simulation.",
    }
