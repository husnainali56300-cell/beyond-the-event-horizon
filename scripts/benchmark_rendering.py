"""Measured rendering-engineering benchmark: profiling, engines, agreement, memory, sampling convergence.

Every number written by this script is measured when it runs; nothing is estimated except
where a field name says ``estimate``. Results go to Git-ignored ``output/``:
- ``rendering_benchmark.json``: all measurements.
- ``rendering_batched_<W>x<H>_brightness.png``: single-sample batched images (true computed resolution).
- ``rendering_supersampled_32x18_k8_radiance.npy``: 8x8 sub-ray reference radiance at 32x18.

Usage (Windows needs the main guard below for worker processes):
    .venv\\Scripts\\python.exe scripts\\benchmark_rendering.py [--skip-serial-64]
"""

from __future__ import annotations

import argparse
import cProfile
import json
import math
import os
import platform
import pstats
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import scipy

from beyond_the_event_horizon import (
    DISK_STATUS_TO_CODE,
    DiskRayStatus,
    DiskTransferMap,
    GeodesicSolverConfig,
    ThinDiskModel,
    adaptive_refinement_mask,
    box_downsample,
    compute_disk_transfer_map,
    compute_disk_transfer_map_batched,
    evaluate_disk_emission_on_transfer_map,
    geometry_code_fingerprint,
    load_simulation_config,
    make_first_light_camera,
    render_grayscale_brightness_rgb,
    supersampled_camera,
    write_rgb_png,
)

HIT = DISK_STATUS_TO_CODE[DiskRayStatus.DISK_HIT]


def peak_process_memory_mb() -> float:
    """Peak resident memory of this process so far (Windows peak working set / POSIX ru_maxrss)."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class _Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        get_process = ctypes.windll.kernel32.GetCurrentProcess
        get_process.restype = wintypes.HANDLE  # pointer-sized; default int truncates on 64-bit
        get_info = ctypes.windll.psapi.GetProcessMemoryInfo
        get_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Counters), wintypes.DWORD]
        get_info.restype = wintypes.BOOL
        counters = _Counters()
        counters.cb = ctypes.sizeof(_Counters)
        if not get_info(get_process(), ctypes.byref(counters), counters.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return counters.PeakWorkingSetSize / 1e6
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3


def timed(fn: Any, *args: Any, **kwargs: Any) -> tuple[Any, float]:
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, time.perf_counter() - t0


def traced_peak_mb(fn: Any, *args: Any, **kwargs: Any) -> float:
    """Peak Python/NumPy heap allocation during ``fn`` (tracemalloc; timing not used)."""
    tracemalloc.start()
    try:
        fn(*args, **kwargs)
        return tracemalloc.get_traced_memory()[1] / 1e6
    finally:
        tracemalloc.stop()


def profile_top(fn: Any, *args: Any, top: int = 10) -> dict[str, Any]:
    prof = cProfile.Profile()
    prof.enable()
    fn(*args)
    prof.disable()
    stats = pstats.Stats(prof)
    total = stats.total_tt  # type: ignore[attr-defined]
    rows = sorted(stats.stats.items(), key=lambda kv: kv[1][2], reverse=True)[:top]  # type: ignore[attr-defined]
    return {
        "profiled_total_seconds_with_profiler_overhead": total,
        "top_functions_by_self_time": [
            {
                "function": f"{Path(file).name}:{line}({name})",
                "calls": int(stat[1]),
                "self_seconds": float(stat[2]),
                "self_share": float(stat[2] / total) if total else 0.0,
            }
            for (file, line, name), stat in rows
        ],
    }


def agreement(ref: DiskTransferMap, bat: DiskTransferMap, i_ref: np.ndarray, i_bat: np.ndarray) -> dict[str, Any]:
    both = (ref.status_codes == HIT) & (bat.status_codes == HIT)
    rel = np.abs(i_bat[both] - i_ref[both]) / i_ref[both]
    return {
        "pixels": int(ref.status_codes.size),
        "status_mismatches": int(np.sum(ref.status_codes != bat.status_codes)),
        "prior_crossing_mismatches_on_hits": int(
            np.sum(ref.prior_equatorial_crossings[both] != bat.prior_equatorial_crossings[both])
        ),
        "max_abs_hit_radius_diff_rg": float(np.max(np.abs(ref.hit_radius_rg[both] - bat.hit_radius_rg[both]))),
        "max_rel_radiance_diff_on_hits": float(np.max(rel)),
        "image_l1_rel_diff": float(np.nansum(np.abs(i_bat - i_ref)) / np.nansum(i_ref)),
    }


def image_errors(img: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    diff = np.abs(img - ref)
    return {
        "l1_rel": float(np.sum(diff) / np.sum(ref)),
        "total_flux_rel": float(abs(img.sum() - ref.sum()) / ref.sum()),
        "max_pixel_diff_over_peak": float(diff.max() / ref.max()),
        "pixels_off_by_more_than_5pct_of_peak": int(np.sum(diff > 0.05 * ref.max())),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-serial-64", action="store_true", help="Skip the ~1-2 min serial reference at 64x36.")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()

    sim = load_simulation_config()
    chi = sim.dimensionless_spin
    inc = sim.inclination_deg_from_spin_axis
    disk = ThinDiskModel(mass_solar_masses=sim.mass_solar_masses, chi=chi, r_out_rg=30.0)
    r_in, r_out = float(disk.r_in_rg), disk.r_out_rg  # type: ignore[arg-type]
    cfg = GeodesicSolverConfig(rtol=1e-10, background_radius=1000.0)
    out_dir = Path(__file__).resolve().parents[1] / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    def cam(w: int, h: int):  # noqa: ANN202
        return make_first_light_camera(width=w, height=h, r_observer=100.0, inclination_deg=inc)

    report: dict[str, Any] = {
        "report_type": "rendering_engineering_benchmark",
        "code_fingerprint_sha256": geometry_code_fingerprint(),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "os": platform.system(),
            "machine": platform.machine(),
            "logical_cpus": os.cpu_count(),
            "workers_used": args.workers,
        },
        "scene": {
            "spin_chi": chi,
            "inclination_deg": inc,
            "r_observer_rg": 100.0,
            "vfov_deg": cam(32, 18).vfov_deg,
            "disk_r_in_rg": r_in,
            "disk_r_out_rg": r_out,
            "rtol": cfg.rtol,
        },
    }

    # 1. Profiles (cProfile roughly doubles wall time; use shares, not absolute seconds)
    print("Profiling ...", flush=True)
    report["profile_reference_16x9"] = profile_top(compute_disk_transfer_map, cam(16, 9), chi, r_in, r_out, cfg)
    report["profile_batched_32x18"] = profile_top(compute_disk_transfer_map_batched, cam(32, 18), chi, r_in, r_out, cfg)

    # 2. Engines, emission, agreement, memory
    resolutions = [(32, 18), (64, 36), (128, 72)]
    bench: list[dict[str, Any]] = []
    batched_maps: dict[tuple[int, int], DiskTransferMap] = {}
    batched_rad: dict[tuple[int, int], np.ndarray] = {}
    for w, h in resolutions + [(256, 144)]:
        c = cam(w, h)
        entry: dict[str, Any] = {"width": w, "height": h, "rays": w * h}
        print(f"{w}x{h}: batched ...", flush=True)
        bat, t_bat = timed(compute_disk_transfer_map_batched, c, chi, r_in, r_out, cfg)
        ev_bat, t_em = timed(evaluate_disk_emission_on_transfer_map, bat, disk, camera=c, solver_cfg=cfg)
        entry["batched"] = {
            "seconds": t_bat,
            "ms_per_ray": 1000.0 * t_bat / (w * h),
            "total_rhs_evaluations": int(bat.rhs_evaluations.sum()),
            "status_counts": bat.status_counts(),
            "max_normalized_h_error": float(np.nanmax(bat.sampled_max_norm_h_error)),
            "max_scaled_carter_error": float(np.nanmax(bat.sampled_max_scaled_q_error)),
            "indirect_hit_pixels": int(np.sum((bat.status_codes == HIT) & (bat.prior_equatorial_crossings > 0))),
        }
        entry["emission_evaluation_seconds"] = t_em
        entry["main_process_peak_resident_mb_after_batched"] = peak_process_memory_mb()
        batched_maps[(w, h)] = bat
        batched_rad[(w, h)] = ev_bat.observed_bolometric_intensity_w_m2_sr
        rgb, _ = render_grayscale_brightness_rgb(ev_bat)
        write_rgb_png(out_dir / f"rendering_batched_{w}x{h}_brightness.png", rgb)

        if (w, h) in resolutions:
            run_serial = (w, h) == (32, 18) or ((w, h) == (64, 36) and not args.skip_serial_64)
            if run_serial:
                print(f"{w}x{h}: reference serial ...", flush=True)
                ref_s, t_ref_s = timed(compute_disk_transfer_map, c, chi, r_in, r_out, cfg, workers=1)
                entry["reference_serial"] = {"seconds": t_ref_s, "ms_per_ray": 1000.0 * t_ref_s / (w * h)}
            print(f"{w}x{h}: reference parallel x{args.workers} ...", flush=True)
            ref_p, t_ref_p = timed(compute_disk_transfer_map, c, chi, r_in, r_out, cfg, workers=args.workers)
            entry["reference_parallel"] = {
                "workers": args.workers,
                "seconds": t_ref_p,
                "ms_per_ray": 1000.0 * t_ref_p / (w * h),
                "total_rhs_evaluations": int(ref_p.rhs_evaluations.sum()),
                "status_counts": ref_p.status_counts(),
                "max_normalized_h_error": float(np.nanmax(ref_p.sampled_max_norm_h_error)),
                "max_scaled_carter_error": float(np.nanmax(ref_p.sampled_max_scaled_q_error)),
            }
            if run_serial:
                entry["parallel_bit_identical_to_serial"] = bool(
                    np.array_equal(ref_s.status_codes, ref_p.status_codes)
                    and np.array_equal(ref_s.hit_radius_rg, ref_p.hit_radius_rg, equal_nan=True)
                )
            ev_ref = evaluate_disk_emission_on_transfer_map(ref_p, disk, camera=c, solver_cfg=cfg)
            entry["batched_vs_reference"] = agreement(
                ref_p, bat, ev_ref.observed_bolometric_intensity_w_m2_sr, batched_rad[(w, h)]
            )
            entry["speedup_batched_vs_reference_parallel"] = t_ref_p / t_bat
            if "reference_serial" in entry:
                entry["speedup_batched_vs_reference_serial"] = entry["reference_serial"]["seconds"] / t_bat
        bench.append(entry)
        print(json.dumps({k: v for k, v in entry.items() if k != "batched"}, default=float)[:400], flush=True)
    report["engine_benchmarks"] = bench

    print("Memory ...", flush=True)
    report["memory"] = {
        "tracemalloc_peak_mb_reference_32x18": traced_peak_mb(compute_disk_transfer_map, cam(32, 18), chi, r_in, r_out, cfg),
        "tracemalloc_peak_mb_batched_128x72": traced_peak_mb(
            compute_disk_transfer_map_batched, cam(128, 72), chi, r_in, r_out, cfg
        ),
        "tracemalloc_peak_mb_batched_256x144": traced_peak_mb(
            compute_disk_transfer_map_batched, cam(256, 144), chi, r_in, r_out, cfg
        ),
        "process_peak_resident_mb_main_process": peak_process_memory_mb(),
        "note": "Worker-process memory for the parallel reference is not included.",
    }

    # 3. Sampling convergence from real traced sub-rays (32x18 base; reference = 8x8 sub-rays)
    print("Sampling convergence ...", flush=True)
    levels = {1: (32, 18), 2: (64, 36), 4: (128, 72), 8: (256, 144)}
    ss: dict[int, np.ndarray] = {}
    for k, res in levels.items():
        img, valid = box_downsample(batched_rad[res], batched_maps[res].status_codes, k)
        if not valid.all():
            raise RuntimeError(f"Supersampled level k={k} contains invalid pixels.")
        ss[k] = img
    np.save(out_dir / "rendering_supersampled_32x18_k8_radiance.npy", ss[8])
    sampling: dict[str, Any] = {
        "base_resolution": "32x18",
        "reference": "8x8 stratified sub-rays per pixel (36,864 traced rays); itself not exact",
        "uniform": {
            f"k{k}": {"rays": 576 * k * k, **image_errors(ss[k], ss[8])} for k in (1, 2, 4)
        },
        "k4_vs_k8_change_as_reference_error_indicator": image_errors(ss[4], ss[8])["l1_rel"],
    }
    base_status = batched_maps[(32, 18)].status_codes
    base_img = batched_rad[(32, 18)]
    adaptive: dict[str, Any] = {}
    for thr in (0.1, 0.25, 0.5):
        mask = adaptive_refinement_mask(base_status, base_img, rel_contrast=thr)
        for k in (2, 4):
            img = np.where(mask, ss[k], base_img)
            adaptive[f"contrast{thr}_k{k}"] = {
                "flagged_pixels": int(mask.sum()),
                "rays": int(576 + mask.sum() * k * k),
                **image_errors(img, ss[8]),
            }
    sampling["adaptive"] = adaptive
    sampling["adaptive_note"] = (
        "Refined pixels use the k x k sub-rays from the k-times map; these are exactly the rays an "
        "adaptive tracer would trace. Ray counts include the base ray per pixel."
    )
    lensed = {}
    for k, res in levels.items():
        st = batched_maps[res].status_codes
        ind = (st == HIT) & (batched_maps[res].prior_equatorial_crossings > 0)
        rad = batched_rad[res]
        lensed[f"{res[0]}x{res[1]}"] = {
            "indirect_hit_rays": int(ind.sum()),
            "indirect_flux_fraction": float(rad[ind].sum() / rad[st == HIT].sum()),
        }
    sampling["lensed_indirect_image"] = lensed
    report["sampling_convergence"] = sampling

    # 4. Solver tolerance convergence (batched, 64x36)
    print("Tolerance convergence ...", flush=True)
    tol: dict[str, Any] = {}
    c64 = cam(64, 36)
    runs = {}
    for rtol in (1e-8, 1e-9, 1e-10, 1e-11, 1e-12):
        cfg_t = GeodesicSolverConfig(rtol=rtol, background_radius=1000.0)
        tm, t_run = timed(compute_disk_transfer_map_batched, c64, chi, r_in, r_out, cfg_t)
        runs[rtol] = (tm, evaluate_disk_emission_on_transfer_map(tm, disk).observed_bolometric_intensity_w_m2_sr, t_run)
    tm_ref, i_ref, _ = runs[1e-12]
    for rtol, (tm, img, t_run) in runs.items():
        both = (tm.status_codes == HIT) & (tm_ref.status_codes == HIT)
        tol[f"{rtol:.0e}"] = {
            "seconds": t_run,
            "status_mismatches_vs_1e-12": int(np.sum(tm.status_codes != tm_ref.status_codes)),
            "max_rel_radiance_diff_vs_1e-12": float(np.max(np.abs(img[both] - i_ref[both]) / i_ref[both])),
        }
    report["tolerance_convergence_64x36"] = tol
    report["process_peak_resident_mb_end"] = peak_process_memory_mb()

    out_path = out_dir / "rendering_benchmark.json"
    out_path.write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")
    print(f"Wrote {out_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
