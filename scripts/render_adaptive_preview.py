"""Bounded adaptive diagnostic preview with validation, repeated timings, and provenance.

Stages (all outputs go to Git-ignored ``output/robust_adaptive/``; earlier outputs are untouched):
1. Pilot: repeated small benchmarks (32x18) of the actual adaptive renderer and of uniform
   single-sample batched tracing, to expose timing variation.
2. Validation (default 64x36): actual adaptive render vs uniform 1x1, uniform 3x3, and a
   higher-sampled uniform 9x9 estimate (itself an approximation, not ground truth).
3. 128x72 adaptive diagnostic with wall-clock and ray limits.
4. 320x180 adaptive diagnostic ONLY if a conservative workload estimate from stage 3 fits the
   configured limits; otherwise the skip and its reason are recorded. Partial results are kept
   and labelled incomplete.

No 1080p / 4K / animation is started. Brightness PNGs are neutral grayscale diagnostics of
bolometric radiance (no tint, noise, bloom, or added rings).

Usage: .venv\\Scripts\\python.exe scripts\\render_adaptive_preview.py [--max-seconds-320 1800] [--max-rays-320 2000000]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from beyond_the_event_horizon import (
    AdaptiveSamplingSettings,
    GeodesicSolverConfig,
    ThinDiskModel,
    box_downsample,
    compute_disk_transfer_map_batched,
    evaluate_disk_emission_on_transfer_map,
    load_simulation_config,
    make_first_light_camera,
    nearest_neighbor_upscale,
    radiance_to_display_rgb,
    render_adaptive,
    supersampled_camera,
    write_rgb_png,
)
from beyond_the_event_horizon.provenance import peak_process_memory_mb, provenance_record

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "output" / "robust_adaptive"


def uniform_image(camera, chi, disk, cfg, k):  # noqa: ANN001, ANN201
    t0 = time.perf_counter()
    cam_k = supersampled_camera(camera, k)
    tmap = compute_disk_transfer_map_batched(cam_k, chi, float(disk.r_in_rg), disk.r_out_rg, cfg)
    ev = evaluate_disk_emission_on_transfer_map(tmap, disk, camera=cam_k, solver_cfg=cfg)
    img, valid = box_downsample(ev.observed_bolometric_intensity_w_m2_sr, tmap.status_codes, k)
    return img, valid, {
        "rays": cam_k.width * cam_k.height,
        "seconds": time.perf_counter() - t0,
        "fallback_rays": int(tmap.fallback_used.sum()),
        "invalid_pixels": int((~valid).sum()),
    }


def compare(img: np.ndarray, ref: np.ndarray) -> dict[str, Any]:
    both = np.isfinite(img) & np.isfinite(ref)
    diff = np.abs(img[both] - ref[both])
    return {
        "normalized_l1": float(diff.sum() / ref[both].sum()),
        "relative_difference_of_summed_pixel_radiance": float(abs(img[both].sum() - ref[both].sum()) / ref[both].sum()),
        "summed_radiance_note": "unweighted sum of pixel radiance samples; NOT observer flux (no solid-angle / detector model)",
        "max_pixel_discrepancy_over_reference_peak": float(diff.max() / ref[both].max()),
        "pixels_compared": int(both.sum()),
        "pixels_invalid_in_either": int((~both).sum()),
    }


def save_render(name: str, r: Any, extra: dict[str, Any]) -> dict[str, Any]:  # noqa: ANN401
    np.save(OUT / f"{name}_radiance_w_m2_sr.npy", r.radiance)
    np.save(OUT / f"{name}_sample_count.npy", r.sample_count)
    np.savez_compressed(
        OUT / f"{name}_masks_and_diagnostics.npz",
        refined=r.refined, invalid=r.invalid, incomplete=r.incomplete, center_status=r.center_status,
        hit_samples=r.hit_samples, south_face_samples=r.south_face_samples,
        prior_crossing_samples=r.prior_crossing_samples, max_prior_crossings=r.max_prior_crossings,
        unresolved_samples=r.unresolved_samples, fallback_samples=r.fallback_samples,
    )
    rgb, mapping = radiance_to_display_rgb(r.radiance, r.invalid, r.incomplete)
    write_rgb_png(OUT / f"{name}_brightness.png", rgb)
    up = max(1, 640 // r.radiance.shape[1])
    if up > 1:
        write_rgb_png(OUT / f"{name}_brightness_nearest_{up}x.png", nearest_neighbor_upscale(rgb, up))
    return {
        "true_computed_resolution": {"width": int(r.radiance.shape[1]), "height": int(r.radiance.shape[0])},
        "completed": r.completed,
        "work": r.work,
        "timings_seconds": r.timings_seconds,
        "invalid_pixels": int(r.invalid.sum()),
        "incomplete_pixels": int(r.incomplete.sum()),
        "unresolved_samples": int(r.unresolved_samples.sum()),
        "samples_after_prior_empty_crossings": int(r.prior_crossing_samples.sum()),
        "south_face_samples": int(r.south_face_samples.sum()),
        "max_prior_crossings": int(r.max_prior_crossings.max()),
        "display_mapping": mapping,
        "main_process_peak_resident_mb_after": peak_process_memory_mb(),
        **extra,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-seconds-128", type=float, default=900.0)
    parser.add_argument("--max-seconds-320", type=float, default=1800.0)
    parser.add_argument("--max-rays-320", type=int, default=2_000_000)
    parser.add_argument("--validation-width", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    prov_start = provenance_record(REPO, [Path(__file__).resolve()])
    sim = load_simulation_config()
    chi, inc = sim.dimensionless_spin, sim.inclination_deg_from_spin_axis
    disk = ThinDiskModel(mass_solar_masses=sim.mass_solar_masses, chi=chi, orbital_sense=1,
                         accretion_rate_solar_masses_per_year=0.1, r_out_rg=30.0)
    cfg = GeodesicSolverConfig(rtol=1e-10, background_radius=1000.0)
    sampling = AdaptiveSamplingSettings(refine_factor=3, corner_probes=True, rel_contrast=0.25)
    cam = lambda w, h: make_first_light_camera(width=w, height=h, r_observer=100.0, inclination_deg=inc)  # noqa: E731
    report: dict[str, Any] = {
        "report_type": "robust_adaptive_diagnostic_preview",
        "provenance_at_start": prov_start,
        "scene": {
            "spin_chi": chi, "inclination_deg": inc, "r_observer_rg": 100.0, "vfov_deg": cam(16, 9).vfov_deg,
            "mass_solar_masses": disk.mass_solar_masses, "accretion_rate_msun_per_yr": disk.accretion_rate_solar_masses_per_year,
            "disk_r_in_rg": float(disk.r_in_rg), "disk_r_out_rg": disk.r_out_rg, "orbital_sense": disk.orbital_sense,
            "color_factor": disk.color_factor, "note": "proposed modeling choices, not measurements",
        },
        "solver": {k: (None if isinstance(v, float) and math.isinf(v) else v) for k, v in cfg.__dict__.items()},
        "sampling": sampling.__dict__,
    }

    # 1. Repeated pilot timings (no profiler).
    print("pilot ...", flush=True)
    pilot: dict[str, list[float]] = {"adaptive_32x18_seconds": [], "uniform1_32x18_seconds": []}
    for _ in range(args.repeats):
        r = render_adaptive(cam(32, 18), chi, disk, cfg, sampling)
        pilot["adaptive_32x18_seconds"].append(r.timings_seconds["total"])
        pilot["uniform1_32x18_seconds"].append(uniform_image(cam(32, 18), chi, disk, cfg, 1)[2]["seconds"])
    report["pilot_repeated_timings"] = {
        **pilot, "adaptive_32x18_rays": r.work["total_rays_traced"],
        "spread_note": "min/max across repeats show run-to-run variation on this machine",
    }

    # 2. Validation against higher uniform sampling.
    vw = args.validation_width
    vh = vw * 9 // 16
    print(f"validation {vw}x{vh} ...", flush=True)
    r_val = render_adaptive(cam(vw, vh), chi, disk, cfg, sampling)
    u1, _, i1 = uniform_image(cam(vw, vh), chi, disk, cfg, 1)
    u3, _, i3 = uniform_image(cam(vw, vh), chi, disk, cfg, 3)
    u9, _, i9 = uniform_image(cam(vw, vh), chi, disk, cfg, 9)
    report["validation"] = {
        "resolution": f"{vw}x{vh}",
        "reference": "uniform 9x9 stratified sub-rays per pixel (batched engine); an approximation, not ground truth",
        "adaptive_actual": {"rays": r_val.work["total_rays_traced"], "seconds": r_val.timings_seconds["total"],
                            "work": r_val.work, "invalid_pixels": int(r_val.invalid.sum()), **compare(r_val.radiance, u9)},
        "uniform_1x1": {**i1, **compare(u1, u9)},
        "uniform_3x3": {**i3, **compare(u3, u9)},
        "uniform_9x9_reference": i9,
        "runtime_ratio_uniform3_over_adaptive": i3["seconds"] / r_val.timings_seconds["total"],
    }
    save_render(f"validation_adaptive_{vw}x{vh}", r_val, {})

    # 3. 128x72 adaptive diagnostic.
    print("128x72 ...", flush=True)
    s128 = AdaptiveSamplingSettings(**{**sampling.__dict__, "max_wall_seconds": args.max_seconds_128})
    r128 = render_adaptive(cam(128, 72), chi, disk, cfg, s128)
    report["preview_128x72"] = save_render("adaptive_128x72", r128, {"limits": {"max_wall_seconds": args.max_seconds_128}})

    # 4. 320x180 only if a conservative estimate fits the limits.
    pixels = 320 * 180
    flagged_frac_128 = r128.work["flagged_pixels"] / (128 * 72)
    est_rays = pixels + 321 * 181 + int(flagged_frac_128 * pixels) * (sampling.refine_factor**2 - 1)
    sec_per_ray = r128.timings_seconds["total"] / r128.work["total_rays_traced"]
    est_seconds = 1.2 * est_rays * sec_per_ray
    decision = {
        "estimate_method": "pilot+probe rays exact; refinement assumes the 128x72 flagged fraction (an upper bound for "
        "edge-dominated flags); time = 1.2 x rays x measured 128x72 seconds per ray",
        "estimated_rays": est_rays, "estimated_seconds": est_seconds,
        "limits": {"max_seconds": args.max_seconds_320, "max_rays": args.max_rays_320},
    }
    if est_seconds <= args.max_seconds_320 and est_rays <= args.max_rays_320:
        print(f"320x180 (estimated {est_seconds:.0f} s) ...", flush=True)
        s320 = AdaptiveSamplingSettings(
            **{**sampling.__dict__, "max_wall_seconds": args.max_seconds_320, "max_rays": args.max_rays_320}
        )
        r320 = render_adaptive(cam(320, 180), chi, disk, cfg, s320)
        report["preview_320x180"] = save_render("adaptive_320x180", r320, {"decision": {**decision, "ran": True}})
    else:
        report["preview_320x180"] = {"decision": {**decision, "ran": False, "reason": "estimate exceeds limits"}}

    prov_end = provenance_record(REPO, [Path(__file__).resolve()])
    report["provenance_at_end"] = prov_end
    report["working_tree_changed_during_run"] = (
        prov_start["git"] != prov_end["git"] or prov_start["source_fingerprints"] != prov_end["source_fingerprints"]
    )
    report["published_commit_clean"] = bool(prov_start["git"]["working_tree_modified"] is False and not report["working_tree_changed_during_run"])
    report["main_process_peak_resident_mb_end"] = peak_process_memory_mb()
    (OUT / "adaptive_preview_report.json").write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")
    print("wrote adaptive_preview_report.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
