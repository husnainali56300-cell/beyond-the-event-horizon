"""Pilot disk ray-tracing benchmark, machine-generated validation diagnostics, and first-light render.

Preserves the existing ``render_diagnostic_shadow.py`` workflow while adding a separate,
documented thin-disk first-light diagnostic pipeline that:
1. Generates machine-readable reconciled numerical validation diagnostics directly from code.
2. Runs a deterministic 20-ray disk-tracing pilot benchmark (direct hits, inner-hole crossings,
   indirect underside/top hits, captured rays, and escaping rays).
3. Selects a conservative 16:9 diagnostic resolution (32x18 or 64x36) supported by measured
   local CPU timing within a bounded wall-clock limit.
4. Saves a reusable ``DiskTransferMap`` geometry cache, verifies cached vs. uncached exact
   agreement, evaluates relativistic Novikov-Thorne emission and ``g^4`` intensity shifts,
   and writes raw float64 bolometric radiance, neutral grayscale brightness PNGs, false-color
   ``g`` diagnostic PNGs, JSON metadata, and a plain-English legend into Git-ignored ``output/``.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import minimize_scalar

from beyond_the_event_horizon import (
    DISK_STATUS_TO_CODE,
    DiskRayStatus,
    GeodesicSolverConfig,
    PinholeCamera,
    ThinDiskModel,
    build_zamo_frame,
    compute_disk_transfer_map,
    evaluate_disk_emission_on_transfer_map,
    initialize_camera_photon,
    kerr_equatorial_circular_orbit,
    kerr_isco_radius,
    kerr_radial_potential_predict,
    load_disk_transfer_map,
    load_simulation_config,
    make_first_light_camera,
    nearest_neighbor_upscale,
    page_thorne_analytic_dimensionless_flux,
    render_frequency_shift_diagnostic_rgb,
    render_grayscale_brightness_rgb,
    save_disk_transfer_map,
    trace_null_geodesic,
    trace_ray_with_thin_disk,
    write_rgb_png,
)


def compute_reconciled_validation_diagnostics(disk_model: ThinDiskModel) -> dict[str, object]:
    """Generate machine-readable validation metrics directly from executed code."""
    chi = disk_model.chi
    r_in = float(disk_model.r_in_rg)  # type: ignore[arg-type]
    r_out = disk_model.r_out_rg

    # 1. Reconciled turning-point vs sampled-knot minimum comparison
    frame = build_zamo_frame(100.0, math.radians(60.0), chi)
    ph_scatter = initialize_camera_photon(
        frame, PinholeCamera.direction_from_sky_angles(0.072, 0.25 * math.pi)
    )
    cfg_val = GeodesicSolverConfig(rtol=1e-10, background_radius=1000.0)
    oracle = kerr_radial_potential_predict(ph_scatter, chi)
    res_scatter = trace_null_geodesic(ph_scatter, chi, cfg_val)
    exact_r_turn = float(oracle.turning_point_radius)  # type: ignore[arg-type]
    loc_r_turn = float(res_scatter.turning_point_radius)  # type: ignore[arg-type]

    # 2. Peak flux & temperature location across [r_in, r_out]
    peak_opt = minimize_scalar(
        lambda r: -disk_model.dimensionless_flux_direct(float(r)),
        bounds=(r_in + 1e-6, min(r_out, r_in + 12.0)),
        method="bounded",
    )
    r_peak = float(peak_opt.x)
    f_peak = disk_model.emitted_flux_w_m2(r_peak, use_interpolation=False)
    t_peak = disk_model.effective_temperature_k(r_peak, use_interpolation=False)
    f_rout = disk_model.emitted_flux_w_m2(r_out, use_interpolation=False)
    t_rout = disk_model.effective_temperature_k(r_out, use_interpolation=False)

    # 3. Quadrature vs Page & Thorne (1974) Eq. (15n) & spline interpolation errors
    probe_radii = [r_in + 0.01, r_in + 0.1, r_peak, 6.0, 15.0, r_out]
    max_pt_rel_err = 0.0
    max_spline_rel_err = 0.0
    for rp in probe_radii:
        f_qd = disk_model.dimensionless_flux_direct(rp)
        f_pt = page_thorne_analytic_dimensionless_flux(rp, chi, disk_model.orbital_sense)
        f_sp = disk_model.dimensionless_flux(rp, use_interpolation=True)
        max_pt_rel_err = max(max_pt_rel_err, abs(f_qd - f_pt) / max(1e-30, abs(f_pt)))
        max_spline_rel_err = max(max_spline_rel_err, abs(f_sp - f_qd) / max(1e-30, abs(f_qd)))

    # 4. Intersection convergence across rtol and max_step on a direct + lensed ray
    ph_conv = initialize_camera_photon(
        frame, PinholeCamera.direction_from_sky_angles(0.068, 0.42 * math.pi)
    )
    ref_hit = trace_ray_with_thin_disk(
        ph_conv,
        chi,
        r_in,
        r_out,
        GeodesicSolverConfig(rtol=1e-12, max_step=0.5, background_radius=1000.0),
    )
    conv_records: list[dict[str, float | int | None]] = []
    for rtol_c, mstep_c in ((1e-6, math.inf), (1e-9, math.inf), (1e-10, math.inf), (1e-10, 1.0), (1e-12, math.inf)):
        cand = trace_ray_with_thin_disk(
            ph_conv,
            chi,
            r_in,
            r_out,
            GeodesicSolverConfig(rtol=rtol_c, max_step=mstep_c, background_radius=1000.0),
        )
        assert cand.hit is not None and ref_hit.hit is not None
        conv_records.append(
            {
                "rtol": rtol_c,
                "max_step": None if math.isinf(mstep_c) else mstep_c,
                "hit_radius_abs_error_rg": abs(cand.hit.radius - ref_hit.hit.radius),
                "hit_phi_abs_error_rad": abs(cand.hit.phi_raw - ref_hit.hit.phi_raw),
                "sampled_max_norm_h_error": cand.sampled_max_normalized_hamiltonian_error,
                "sampled_max_scaled_q_error": cand.sampled_max_scaled_carter_error,
                "rhs_evaluations": cand.rhs_evaluations,
            }
        )

    orb_isco = kerr_equatorial_circular_orbit(r_in, chi, disk_model.orbital_sense)
    return {
        "reconciled_invariant_definitions": {
            "normalized_hamiltonian_error": (
                "|H| / max(1.0, 0.5*|g^{tt} p_t^2| + |g^{tphi} p_t p_phi| + "
                "0.5*|g^{rr} p_r^2| + 0.5*|g^{thth} p_theta^2| + 0.5*|g^{phph} p_phi^2|)"
            ),
            "scaled_carter_error": "|Q - Q_0| / max(1.0, |Q_0|, E_photon^2)",
            "extremum_scope": "Sampled maxima across accepted DOP853 solver knots (plus localized disk-hit point).",
            "closest_approach_distinction": (
                "min_radius is the discrete minimum over saved solver knots; "
                "turning_point_radius is root-localized where p_r(lambda) = 0."
            ),
        },
        "turning_point_reconciliation_sample": {
            "ray_alpha_rad": 0.072,
            "ray_screen_polar_rad": 0.25 * math.pi,
            "algebraic_quartic_turning_radius_rg": exact_r_turn,
            "event_localized_turning_radius_rg": loc_r_turn,
            "sampled_knot_min_radius_rg": res_scatter.min_radius,
            "localized_abs_error_rg": abs(loc_r_turn - exact_r_turn),
            "sampled_knot_abs_error_rg": abs(res_scatter.min_radius - exact_r_turn),
        },
        "isco_and_orbital_benchmarks": {
            "schwarzschild_isco_rg": kerr_isco_radius(0.0, 1),
            "kerr_prograde_0p9_isco_rg": kerr_isco_radius(0.9, 1),
            "kerr_retrograde_0p9_isco_rg": kerr_isco_radius(0.9, -1),
            "isco_angular_velocity_tg_inv": orb_isco.angular_velocity,
            "isco_specific_energy": orb_isco.specific_energy,
            "isco_specific_angular_momentum": orb_isco.specific_angular_momentum,
        },
        "surface_flux_and_temperature_summary": {
            "flux_at_r_in_w_m2": disk_model.emitted_flux_w_m2(r_in, use_interpolation=False),
            "peak_flux_radius_rg": r_peak,
            "peak_emitted_flux_w_m2": f_peak,
            "peak_effective_temperature_k": t_peak,
            "outer_edge_radius_rg": r_out,
            "outer_edge_emitted_flux_w_m2": f_rout,
            "outer_edge_effective_temperature_k": t_rout,
            "max_rel_diff_quadrature_vs_page_thorne_closed_form": max_pt_rel_err,
            "max_rel_diff_spline_vs_direct_quadrature": max_spline_rel_err,
            "eddington_consistency": disk_model.eddington_consistency_summary(),
        },
        "disk_intersection_convergence": conv_records,
    }


def run_disk_pilot_benchmark(
    disk_model: ThinDiskModel,
    r_observer: float,
    inclination_deg: float,
    solver_cfg: GeodesicSolverConfig,
) -> dict[str, object]:
    """Benchmark 20 deterministic rays spanning direct, inner-hole, indirect, captured, and escaping paths."""
    chi = disk_model.chi
    r_in = float(disk_model.r_in_rg)  # type: ignore[arg-type]
    r_out = disk_model.r_out_rg
    frame = build_zamo_frame(r_observer, math.radians(inclination_deg), chi)

    pilot_specs: list[tuple[str, float, float]] = [
        ("direct_approaching_mid", 0.140, math.pi),
        ("direct_approaching_inner", 0.055, math.pi),
        ("direct_receding_mid", 0.140, 0.0),
        ("direct_receding_outer", 0.240, 0.0),
        ("direct_front_foreground_over_shadow", 0.028, 1.45 * math.pi),
        ("direct_front_mid", 0.095, 1.50 * math.pi),
        ("direct_back_top_arch", 0.075, 0.45 * math.pi),
        ("direct_back_ne", 0.110, 0.25 * math.pi),
        ("direct_back_nw", 0.110, 0.75 * math.pi),
        ("inner_hole_captured_center", 0.000, 0.0),
        ("inner_hole_captured_left", 0.025, math.pi),
        ("inner_hole_captured_right", 0.035, 0.0),
        ("indirect_photon_ring_underside", 0.03555, 0.75 * math.pi),
        ("empty_hole_multi_crossing_escape", 0.0360, 0.75 * math.pi),
        ("near_photon_ring_left", 0.033, math.pi),
        ("near_photon_ring_right", 0.065, 0.0),
        ("outer_empty_escape_left", 0.340, math.pi),
        ("outer_empty_escape_right", 0.340, 0.0),
        ("outer_empty_escape_top", 0.200, 0.45 * math.pi),
        ("outer_empty_escape_bottom", 0.200, 1.55 * math.pi),
    ]

    counts: Counter[str] = Counter()
    indirect_hits = 0
    total_rhs = 0
    max_norm_h = 0.0
    max_scaled_q = 0.0
    ray_records: list[dict[str, object]] = []

    t0 = time.perf_counter()
    for label, alpha_rad, polar_rad in pilot_specs:
        n_vec = PinholeCamera.direction_from_sky_angles(alpha_rad, polar_rad)
        ph = initialize_camera_photon(frame, n_vec)
        res = trace_ray_with_thin_disk(ph, chi, r_in, r_out, solver_cfg)

        counts[res.status.value] += 1
        if res.status == DiskRayStatus.DISK_HIT and res.prior_equatorial_crossings > 0:
            indirect_hits += 1
        total_rhs += res.rhs_evaluations
        max_norm_h = max(max_norm_h, res.sampled_max_normalized_hamiltonian_error)
        max_scaled_q = max(max_scaled_q, res.sampled_max_scaled_carter_error)

        ray_records.append(
            {
                "label": label,
                "alpha_rad": alpha_rad,
                "screen_polar_rad": polar_rad,
                "status": res.status.value,
                "hit_radius_rg": res.hit.radius if res.hit is not None else None,
                "surface_side": res.hit.surface_side if res.hit is not None else None,
                "prior_equatorial_crossings": res.prior_equatorial_crossings,
                "rhs_evaluations": res.rhs_evaluations,
                "sampled_max_norm_h_error": res.sampled_max_normalized_hamiltonian_error,
                "sampled_max_scaled_q_error": res.sampled_max_scaled_carter_error,
            }
        )
    elapsed = time.perf_counter() - t0
    n_rays = len(pilot_specs)
    mean_s = elapsed / n_rays

    return {
        "rays_completed": n_rays,
        "elapsed_seconds": elapsed,
        "mean_seconds_per_ray": mean_s,
        "total_rhs_evaluations": total_rhs,
        "mean_rhs_evaluations_per_ray": total_rhs / n_rays,
        "status_counts": dict(counts),
        "indirect_disk_hits_in_pilot": indirect_hits,
        "sampled_max_norm_h_error": max_norm_h,
        "sampled_max_scaled_q_error": max_scaled_q,
        "estimated_32x18_seconds": 32 * 18 * mean_s,
        "estimated_64x36_seconds": 64 * 36 * mean_s,
        "rays": ray_records,
    }


def select_first_light_resolution(
    pilot_stats: dict[str, object],
    max_wall_seconds: float,
    req_width: int | None,
    req_height: int | None,
) -> tuple[int, int] | None:
    if req_width is not None and req_height is not None:
        return req_width, req_height
    mean_s = float(pilot_stats["mean_seconds_per_ray"])  # type: ignore[arg-type]
    if 64 * 36 * mean_s * 1.5 <= min(max_wall_seconds, 25.0):
        return 64, 36
    if 32 * 18 * mean_s * 1.5 <= max_wall_seconds:
        return 32, 18
    if 16 * 9 * mean_s * 1.2 <= max_wall_seconds:
        return 16, 9
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-only", action="store_true", help="Run only validation + 20-ray pilot.")
    parser.add_argument("--max-seconds", type=float, default=90.0, help="Wall-clock cap for image trace.")
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    args = parser.parse_args()

    sim_cfg = load_simulation_config()
    disk_model = ThinDiskModel(
        mass_solar_masses=sim_cfg.mass_solar_masses,
        chi=sim_cfg.dimensionless_spin,
        accretion_rate_solar_masses_per_year=0.1,
        orbital_sense=1,
        r_out_rg=30.0,
        color_factor=1.0,
    )
    solver_cfg = GeodesicSolverConfig(
        rtol=1e-10,
        horizon_buffer=1e-2,
        background_radius=1000.0,
        axis_buffer=1e-5,
        max_affine_span=5000.0,
        max_rhs_evaluations=50_000,
    )
    r_observer = 100.0
    inc_deg = sim_cfg.inclination_deg_from_spin_axis

    repo_root = Path(__file__).resolve().parents[1]
    out_dir = repo_root / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    validation = compute_reconciled_validation_diagnostics(disk_model)
    (out_dir / "thin_disk_validation_metrics.json").write_text(
        json.dumps(validation, indent=2) + "\n", encoding="utf-8"
    )

    pilot = run_disk_pilot_benchmark(disk_model, r_observer, inc_deg, solver_cfg)
    print("=== THIN-DISK PILOT BENCHMARK (20 DETERMINISTIC RAYS) ===")
    print(
        f"Completed {pilot['rays_completed']} rays in {pilot['elapsed_seconds']:.4f} s "
        f"({pilot['mean_seconds_per_ray'] * 1000.0:.2f} ms/ray, "
        f"total RHS evals={pilot['total_rhs_evaluations']})"
    )
    print(f"Pilot statuses: {pilot['status_counts']} (indirect hits={pilot['indirect_disk_hits_in_pilot']})")

    if args.pilot_only:
        (out_dir / "first_light_pilot_benchmark.json").write_text(
            json.dumps(pilot, indent=2) + "\n", encoding="utf-8"
        )
        return 0

    chosen = select_first_light_resolution(pilot, args.max_seconds, args.width, args.height)
    if chosen is None:
        print("Pilot timing exceeded conservative wall-clock threshold; skipping image.")
        return 0

    width, height = chosen
    camera = make_first_light_camera(
        width=width,
        height=height,
        r_observer=r_observer,
        inclination_deg=inc_deg,
    )

    # Stage 1: Trace geometry transfer map and save reusable cache
    tmap = compute_disk_transfer_map(
        camera,
        disk_model.chi,
        float(disk_model.r_in_rg),  # type: ignore[arg-type]
        disk_model.r_out_rg,
        solver_cfg,
        max_wall_seconds=args.max_seconds,
    )
    cache_npz, cache_json = save_disk_transfer_map(tmap, out_dir / "first_light_transfer_map.npz")

    # Stage 2: Evaluate emission directly and verify exact agreement when reloaded from cache
    eval_uncached = evaluate_disk_emission_on_transfer_map(
        tmap, disk_model, allow_incomplete=not tmap.completed
    )
    tmap_reloaded = load_disk_transfer_map(cache_npz, allow_incomplete=not tmap.completed)
    t_cache_eval0 = time.perf_counter()
    eval_cached = evaluate_disk_emission_on_transfer_map(
        tmap_reloaded,
        disk_model,
        allow_incomplete=not tmap.completed,
        camera=camera,
        solver_cfg=solver_cfg,
    )
    cache_eval_ms = (time.perf_counter() - t_cache_eval0) * 1000.0
    max_cache_diff = float(
        np.nanmax(
            np.abs(
                eval_cached.observed_bolometric_intensity_w_m2_sr
                - eval_uncached.observed_bolometric_intensity_w_m2_sr
            )
        )
    )

    # Stage 3: Save linear float64 radiance & render grayscale + false-color g diagnostics
    raw_ibol_npy = out_dir / "first_light_bolometric_intensity_w_m2_sr.npy"
    raw_g_npy = out_dir / "first_light_frequency_shift_g.npy"
    np.save(raw_ibol_npy, eval_cached.observed_bolometric_intensity_w_m2_sr)
    np.save(raw_g_npy, eval_cached.frequency_shift_g)

    gray_rgb, display_info = render_grayscale_brightness_rgb(eval_cached, exposure_scale=1.0, gamma=2.2)
    g_rgb, g_info = render_frequency_shift_diagnostic_rgb(eval_cached, g_min=0.45, g_max=1.45)

    upscale = 8
    gray_native_png = out_dir / "first_light_brightness_native.png"
    gray_8x_png = out_dir / f"first_light_brightness_nearest_{upscale}x.png"
    g_native_png = out_dir / "first_light_redshift_diagnostic_native.png"
    g_8x_png = out_dir / f"first_light_redshift_diagnostic_nearest_{upscale}x.png"

    write_rgb_png(gray_native_png, gray_rgb)
    write_rgb_png(gray_8x_png, nearest_neighbor_upscale(gray_rgb, upscale))
    write_rgb_png(g_native_png, g_rgb)
    write_rgb_png(g_8x_png, nearest_neighbor_upscale(g_rgb, upscale))

    hit_mask = tmap.status_codes == DISK_STATUS_TO_CODE[DiskRayStatus.DISK_HIT]
    outer_border_hits = int(
        np.sum(hit_mask[0, :])
        + np.sum(hit_mask[-1, :])
        + np.sum(hit_mask[1:-1, 0])
        + np.sum(hit_mask[1:-1, -1])
    )
    indirect_pixel_hits = int(np.sum(hit_mask & (tmap.prior_equatorial_crossings > 0)))
    south_face_hits = int(np.sum(hit_mask & (tmap.surface_side_code < 0)))
    north_face_hits = int(np.sum(hit_mask & (tmap.surface_side_code > 0)))

    hit_g_vals = eval_cached.frequency_shift_g[hit_mask]
    hit_ibol_vals = eval_cached.observed_bolometric_intensity_w_m2_sr[hit_mask]

    status_counts = tmap.status_counts()
    report = {
        "report_type": "kerr_thin_disk_first_light_diagnostic",
        "completed": tmap.completed,
        "disclaimer": (
            "Scientific first-light diagnostic for an idealized stationary zero-torque "
            "Novikov-Thorne thin disk using proposed simulation parameters. Includes no "
            "finite thickness, GRMHD turbulence, corona, returning radiation, lens flare, "
            "or artistic color grading."
        ),
        "true_computed_resolution": {
            "width": width,
            "height": height,
            "total_pixels": width * height,
        },
        "enlarged_viewing_copies": {
            "upscale_factor": upscale,
            "width": width * upscale,
            "height": height * upscale,
            "method": f"{upscale}x exact integer nearest-neighbor pixel replication (non-generative)",
            "unresolved_feature_note": (
                "Narrow higher-order photon rings are sub-pixel at this diagnostic resolution "
                "and are NOT claimed to be spatially resolved."
            ),
        },
        "camera_comparison_and_framing": {
            "preserved_shadow_camera_vfov_deg": 10.0,
            "first_light_camera_vfov_deg": camera.vfov_deg,
            "first_light_camera_hfov_deg": math.degrees(2.0 * math.atan(camera.tan_half_hfov)),
            "r_observer_rg": camera.r_observer,
            "inclination_deg_from_spin_axis": camera.inclination_deg,
            "outer_disk_cropped_at_image_border": outer_border_hits > 0,
            "border_disk_hit_pixels": outer_border_hits,
        },
        "disk_parameters": {
            "parameter_status": "proposed_simulation_parameters",
            "mass_solar_masses": disk_model.mass_solar_masses,
            "dimensionless_spin_chi": disk_model.chi,
            "orbital_sense": disk_model.orbital_sense,
            "orbital_branch_description": "prograde (+phi co-rotating with +0.9 black-hole spin)",
            "r_in_rg": disk_model.r_in_rg,
            "r_out_rg": disk_model.r_out_rg,
            "accretion_rate_solar_masses_per_year": disk_model.accretion_rate_solar_masses_per_year,
            "accretion_rate_kg_per_s": disk_model.accretion_rate_si_kg_s,
            "color_factor_f_col": disk_model.color_factor,
        },
        "pilot_benchmark": pilot,
        "image_execution_and_counts": {
            "geometry_trace_elapsed_seconds": tmap.metadata["execution"]["elapsed_seconds"],
            "mean_milliseconds_per_pixel": (
                float(tmap.metadata["execution"]["elapsed_seconds"])
                / max(1, width * height - status_counts[DiskRayStatus.UNCOMPUTED.value])
            )
            * 1000.0,
            "total_rhs_evaluations": tmap.metadata["execution"]["total_rhs_evaluations"],
            "cached_emission_evaluation_milliseconds": cache_eval_ms,
            "cached_vs_uncached_max_abs_radiance_diff": max_cache_diff,
            "pixel_counts": status_counts,
            "disk_hit_breakdown": {
                "total_disk_hits": status_counts[DiskRayStatus.DISK_HIT.value],
                "direct_hits_zero_prior_crossings": status_counts[DiskRayStatus.DISK_HIT.value]
                - indirect_pixel_hits,
                "indirect_hits_with_prior_empty_crossings": indirect_pixel_hits,
                "north_top_face_hits": north_face_hits,
                "south_bottom_face_hits": south_face_hits,
            },
            "observed_radiance_and_shift_ranges_on_hits": {
                "g_min": float(np.min(hit_g_vals)) if hit_g_vals.size > 0 else None,
                "g_max": float(np.max(hit_g_vals)) if hit_g_vals.size > 0 else None,
                "observed_bolometric_intensity_min_w_m2_sr": (
                    float(np.min(hit_ibol_vals)) if hit_ibol_vals.size > 0 else None
                ),
                "observed_bolometric_intensity_max_w_m2_sr": (
                    float(np.max(hit_ibol_vals)) if hit_ibol_vals.size > 0 else None
                ),
            },
            "sampled_invariant_maxima": {
                "max_abs_hamiltonian_error": float(np.nanmax(tmap.sampled_max_abs_h_error)),
                "max_normalized_hamiltonian_error": float(np.nanmax(tmap.sampled_max_norm_h_error)),
                "max_scaled_carter_error": float(np.nanmax(tmap.sampled_max_scaled_q_error)),
            },
        },
        "display_mappings": {
            "grayscale_brightness": display_info,
            "frequency_shift_false_color": g_info,
        },
        "validation_metrics_file": "thin_disk_validation_metrics.json",
    }
    report_path = out_dir / "first_light_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    legend_md = f"""# Thin-Disk First-Light Diagnostic Legend

- **Completion status:** `{"COMPLETE" if tmap.completed else "INCOMPLETE (wall-clock limit reached)"}`
- **True computed resolution:** `{width} × {height}` (`{width * height}` individual ray integrations; enlarged `{width * upscale} × {height * upscale}` viewing copies use `{upscale}×` exact integer nearest-neighbor replication with **zero** generative smoothing or painted rings).
- **Camera framing (`VFOV = {camera.vfov_deg}°` vs. preserved `10°` shadow camera):** ZAMO at `r = {r_observer} r_g`, inclination `{inc_deg}°`, `16:9` square pixels (`HFOV ≈ {math.degrees(2.0 * math.atan(camera.tan_half_hfov)):.1f}°`). Outer `r_out = {disk_model.r_out_rg} r_g` disk cropped at image border: **`{"Yes" if outer_border_hits > 0 else "No (0 border disk-hit pixels)"}`**.
- **Brightness image (`first_light_brightness_native.png` / `first_light_brightness_nearest_{upscale}x.png`):**
  - Neutral grayscale global power-law encoding (`gamma = {display_info["gamma"]}`) normalized to peak linear `I_bol,obs = {display_info["reference_max_intensity_w_m2_sr"]:.4e} W m^-2 sr^-1` (raw linear `float64` values preserved separately in `first_light_bolometric_intensity_w_m2_sr.npy`).
  - Screen-left (`+phi` approaching gas) is strongly brightened by relativistic Doppler beaming (`g^4`), while screen-right (receding gas) is dimmed; light from behind the black hole bends over the top and under the bottom of the central inner-ISCO dark region.
  - Valid zero-radiance pixels (`escaped_background` and `captured_near_horizon` with no disk hit) appear `(0, 0, 0)` black; non-valid rays use distinct colors: Cyan `(0, 200, 220)` coordinate boundary, Amber `(255, 190, 0)` budget exhausted, Red `(230, 30, 50)` solver failure, Magenta `(180, 0, 200)` uncomputed.
- **Frequency-shift false-color map (`first_light_redshift_diagnostic_native.png` / `first_light_redshift_diagnostic_nearest_{upscale}x.png`):**
  - **False-color scientific diagnostic of `g = nu_obs / nu_emit`, NOT a visible-light photograph.**
  - Blue (`g > 1`): net Doppler blueshift on the approaching left disk side.
  - Off-white (`g = 1`): zero net shift.
  - Red (`g < 1`): net gravitational + receding Doppler redshift.
  - Dark slate `(18, 20, 26)`: valid non-disk ray (escaped or captured through inner hole).

## Pixel Outcome Counts (`{width * height}` total)

| Status | Count | Notes |
| :--- | ---: | :--- |
| `disk_hit` | {status_counts["disk_hit"]} | `{north_face_hits}` top-face (`+z`) hits, `{south_face_hits}` lensed underside (`-z`) hits (`{indirect_pixel_hits}` indirect hits with `>= 1` prior empty crossing) |
| `captured_near_horizon` | {status_counts["captured_near_horizon"]} | Passed through inner ISCO hole into near-horizon capture buffer |
| `escaped_background` | {status_counts["escaped_background"]} | Missed disk (or passed through empty regions) to `r = 1000 r_g` |
| `unsupported_coordinate_boundary` | {status_counts["unsupported_coordinate_boundary"]} | Polar-axis or coplanar/grazing guard |
| `budget_exhausted` | {status_counts["budget_exhausted"]} | Unresolved ray (affine span or RHS limit) |
| `integration_failure` | {status_counts["integration_failure"]} | Numerical ODE failure |
| `uncomputed` | {status_counts["uncomputed"]} | Not reached before wall-clock timeout |
"""
    (out_dir / "first_light_legend.md").write_text(legend_md, encoding="utf-8")

    print(f"\n=== FIRST-LIGHT THIN-DISK RENDER ({width}x{height}, completed={tmap.completed}) ===")
    print(
        f"Geometry trace: {tmap.metadata['execution']['elapsed_seconds']:.3f} s "
        f"({report['image_execution_and_counts']['mean_milliseconds_per_pixel']:.2f} ms/pixel), "  # type: ignore[index]
        f"cached emission eval: {cache_eval_ms:.2f} ms (max cache diff={max_cache_diff:.2e})"
    )
    print(f"Pixel counts: {status_counts}")
    print(f"Disk hit breakdown: {report['image_execution_and_counts']['disk_hit_breakdown']}")  # type: ignore[index]
    print(
        f"Hit g range: [{report['image_execution_and_counts']['observed_radiance_and_shift_ranges_on_hits']['g_min']:.4f}, "  # type: ignore[index]
        f"{report['image_execution_and_counts']['observed_radiance_and_shift_ranges_on_hits']['g_max']:.4f}], "  # type: ignore[index]
        f"I_bol,obs max: {report['image_execution_and_counts']['observed_radiance_and_shift_ranges_on_hits']['observed_bolometric_intensity_max_w_m2_sr']:.4e} W m^-2 sr^-1"  # type: ignore[index]
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
