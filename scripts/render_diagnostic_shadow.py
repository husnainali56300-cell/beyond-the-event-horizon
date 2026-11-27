"""Pilot CPU ray-tracing benchmark and low-resolution diagnostic Kerr shadow generator.

Runs a deterministic 16-ray pilot benchmark first (including captured, escaping,
and near-critical rays), selects a conservative diagnostic resolution (32x18 or
64x36) supported by actual local CPU timing, and writes non-deceptive diagnostic
outputs into the Git-ignored ``output/`` directory without private machine paths.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import struct
import sys
import time
import zlib

import numpy as np

from beyond_the_event_horizon import (
    GeodesicSolverConfig,
    PinholeCamera,
    RayOutcome,
    build_zamo_frame,
    initialize_camera_photon,
    kerr_radial_potential_predict,
    load_simulation_config,
    trace_null_geodesic,
)

# Distinct RGB palette so non-captured failures/timeouts NEVER masquerade as black shadow pixels.
OUTCOME_CODE_AND_RGB: dict[RayOutcome, tuple[int, tuple[int, int, int], str]] = {
    RayOutcome.CAPTURED_NEAR_HORIZON: (
        1,
        (0, 0, 0),
        "Black (#000000): Ray crossed the near-horizon capture buffer r_+ + delta_r inward.",
    ),
    RayOutcome.ESCAPED_BACKGROUND: (
        2,
        (235, 240, 245),
        "Light gray-white (#EBF0F5): Ray escaped outward across the finite background sphere (r = 1000 r_g).",
    ),
    RayOutcome.UNSUPPORTED_COORDINATE_BOUNDARY: (
        3,
        (0, 200, 220),
        "Cyan (#00C8DC): Ray approached the Boyer-Lindquist polar coordinate axis guard buffer.",
    ),
    RayOutcome.BUDGET_EXHAUSTED: (
        4,
        (255, 190, 0),
        "Amber (#FFBE00): Unresolved ray — exhausted affine-parameter span or RHS evaluation budget.",
    ),
    RayOutcome.INTEGRATION_FAILURE: (
        5,
        (230, 30, 50),
        "Red (#E61E32): Numerical ODE solver failure.",
    ),
    RayOutcome.UNCOMPUTED: (
        0,
        (180, 0, 200),
        "Magenta (#B400C8): Uncomputed pixel (wall-clock time limit reached before tracing).",
    ),
}


def _write_rgb_png(path: Path, rgb: np.ndarray) -> None:
    """Write an 8-bit RGB uint8 image ``(H, W, 3)`` as a valid lossless PNG using stdlib zlib."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB array of shape (H, W, 3).")
    height, width, _ = rgb.shape

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    # Prepend filter byte 0 (None) to each scanline
    raw_rows = b"".join(b"\x00" + rgb[row].tobytes() for row in range(height))
    compressed = zlib.compress(raw_rows, level=9)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", compressed)
        + _chunk(b"IEND", b"")
    )
    path.write_bytes(png_bytes)


def _nearest_neighbor_upscale(rgb: np.ndarray, factor: int) -> np.ndarray:
    """Enlarge an RGB grid by exact integer pixel replication (non-generative, zero smoothing)."""
    return np.repeat(np.repeat(rgb, factor, axis=0), factor, axis=1)


def run_pilot_benchmark(
    chi: float,
    r_observer: float,
    inclination_deg: float,
    solver_cfg: GeodesicSolverConfig,
) -> dict[str, object]:
    """Run a deterministic 16-ray pilot group spanning captured, near-critical, and escaping rays."""
    frame = build_zamo_frame(r_observer, math.radians(inclination_deg), chi)

    # Deterministic 16-ray set (non-meridional azimuths where needed + true prograde ~0.033
    # and retrograde ~0.065 critical rims for chi=+0.9, theta=60 deg, r=100 r_g):
    pilot_specs: list[tuple[str, float, float]] = [
        ("axis_center", 0.0, 0.0),
        ("captured_left_0p020", 0.020, math.pi),
        ("captured_right_0p040", 0.040, 0.0),
        ("captured_diag_0p025", 0.025, 0.35 * math.pi),
        ("near_crit_left_in_0p032", 0.032, math.pi),
        ("near_crit_left_out_0p034", 0.034, math.pi),
        ("near_crit_right_in_0p063", 0.063, 0.0),
        ("near_crit_right_out_0p066", 0.066, 0.0),
        ("near_crit_ne_out_0p058", 0.058, 0.35 * math.pi),
        ("near_crit_sw_in_0p042", 0.042, 1.35 * math.pi),
        ("escaped_left_0p060", 0.060, math.pi),
        ("escaped_right_0p080", 0.080, 0.0),
        ("escaped_ne_0p075", 0.075, 0.30 * math.pi),
        ("escaped_se_0p075", 0.075, 1.70 * math.pi),
        ("escaped_nw_0p085", 0.085, 0.70 * math.pi),
        ("escaped_sw_0p085", 0.085, 1.30 * math.pi),
    ]

    counts: Counter[str] = Counter()
    total_rhs_evals = 0
    max_h_err = 0.0
    max_h_norm_err = 0.0
    max_q_err = 0.0
    oracle_disagreements = 0
    per_ray_records: list[dict[str, object]] = []

    t_start = time.perf_counter()
    for label, alpha_rad, polar_rad in pilot_specs:
        n_vec = PinholeCamera.direction_from_sky_angles(alpha_rad, polar_rad)
        ph = initialize_camera_photon(frame, n_vec)
        oracle = kerr_radial_potential_predict(ph, chi)
        res = trace_null_geodesic(ph, chi, solver_cfg)

        counts[res.outcome.value] += 1
        total_rhs_evals += res.rhs_evaluations
        max_h_err = max(max_h_err, res.max_abs_hamiltonian_error)
        max_h_norm_err = max(max_h_norm_err, res.max_normalized_hamiltonian_error)
        max_q_err = max(max_q_err, res.max_scaled_carter_error)
        if res.outcome != oracle.predicted_outcome:
            oracle_disagreements += 1

        per_ray_records.append(
            {
                "label": label,
                "alpha_rad": alpha_rad,
                "screen_polar_rad": polar_rad,
                "outcome": res.outcome.value,
                "oracle_outcome": oracle.predicted_outcome.value,
                "rhs_evaluations": res.rhs_evaluations,
                "min_radius_rg": res.min_radius,
                "max_abs_hamiltonian_error": res.max_abs_hamiltonian_error,
                "max_normalized_hamiltonian_error": res.max_normalized_hamiltonian_error,
                "max_scaled_carter_error": res.max_scaled_carter_error,
            }
        )
    elapsed_s = time.perf_counter() - t_start

    n_rays = len(pilot_specs)
    mean_ray_s = elapsed_s / n_rays
    return {
        "rays_completed": n_rays,
        "elapsed_seconds": elapsed_s,
        "mean_seconds_per_ray": mean_ray_s,
        "total_rhs_evaluations": total_rhs_evals,
        "mean_rhs_evaluations_per_ray": total_rhs_evals / n_rays,
        "outcome_counts": dict(counts),
        "oracle_disagreements": oracle_disagreements,
        "max_abs_hamiltonian_error": max_h_err,
        "max_normalized_hamiltonian_error": max_h_norm_err,
        "max_scaled_carter_error": max_q_err,
        "estimated_32x18_seconds": 32 * 18 * mean_ray_s,
        "estimated_64x36_seconds": 64 * 36 * mean_ray_s,
        "rays": per_ray_records,
    }


def select_diagnostic_resolution(
    pilot_stats: dict[str, object],
    max_wall_seconds: float,
    requested_width: int | None,
    requested_height: int | None,
) -> tuple[int, int] | None:
    """Choose a conservative 16:9 diagnostic size from actual pilot ray timing."""
    if requested_width is not None and requested_height is not None:
        return requested_width, requested_height

    mean_s = float(pilot_stats["mean_seconds_per_ray"])  # type: ignore[arg-type]
    # Escalate to 64x36 only when pilot measurements support completing well under ~25 s;
    # choose 32x18 when practical within max_wall_seconds (with 1.5x safety margin);
    # otherwise reduce to 16x9.
    if 64 * 36 * mean_s * 1.5 <= min(max_wall_seconds, 25.0):
        return 64, 36
    if 32 * 18 * mean_s * 1.5 <= max_wall_seconds:
        return 32, 18
    if 16 * 9 * mean_s * 1.2 <= max_wall_seconds:
        return 16, 9
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-only", action="store_true", help="Run only the 16-ray pilot benchmark.")
    parser.add_argument("--max-seconds", type=float, default=60.0, help="Wall-clock budget for diagnostic image.")
    parser.add_argument("--width", type=int, default=None, help="Optional explicit diagnostic width.")
    parser.add_argument("--height", type=int, default=None, help="Optional explicit diagnostic height.")
    args = parser.parse_args()

    sim_cfg = load_simulation_config()
    chi = sim_cfg.dimensionless_spin
    inc_deg = sim_cfg.inclination_deg_from_spin_axis
    r_observer = 100.0
    vfov_deg = 10.0

    solver_cfg = GeodesicSolverConfig(
        rtol=1e-10,
        horizon_buffer=1e-2,
        background_radius=1000.0,
        axis_buffer=1e-5,
        max_affine_span=5000.0,
        max_rhs_evaluations=50_000,
    )

    repo_root = Path(__file__).resolve().parents[1]
    out_dir = repo_root / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    pilot = run_pilot_benchmark(chi, r_observer, inc_deg, solver_cfg)
    print("=== PILOT RAY BENCHMARK (16 DETERMINISTIC RAYS) ===")
    print(
        f"Completed {pilot['rays_completed']} rays in {pilot['elapsed_seconds']:.4f} s "
        f"({pilot['mean_seconds_per_ray'] * 1000.0:.2f} ms/ray, "
        f"total RHS evals={pilot['total_rhs_evaluations']}, "
        f"oracle disagreements={pilot['oracle_disagreements']})"
    )
    print(f"Pilot outcomes: {pilot['outcome_counts']}")

    if args.pilot_only:
        (out_dir / "pilot_ray_benchmark.json").write_text(
            json.dumps(pilot, indent=2) + "\n", encoding="utf-8"
        )
        return 0

    chosen_res = select_diagnostic_resolution(
        pilot, args.max_seconds, args.width, args.height
    )
    if chosen_res is None:
        report_skip = {
            "completed_image": False,
            "reason": "Pilot benchmark exceeded conservative wall-clock threshold.",
            "pilot_benchmark": pilot,
        }
        (out_dir / "diagnostic_shadow_report.json").write_text(
            json.dumps(report_skip, indent=2) + "\n", encoding="utf-8"
        )
        print("Skipped image generation due to conservative timing threshold.")
        return 0

    width, height = chosen_res
    camera = PinholeCamera(
        r_observer=r_observer,
        inclination_deg=inc_deg,
        phi_observer=0.0,
        t_observer=0.0,
        vfov_deg=vfov_deg,
        width=width,
        height=height,
    )
    frame = camera.build_frame(chi)

    code_grid = np.zeros((height, width), dtype=np.uint8)
    rgb_grid = np.zeros((height, width, 3), dtype=np.uint8)
    # Pre-fill as UNCOMPUTED so partial runs never show uncomputed pixels as black!
    uncomp_code, uncomp_rgb, _ = OUTCOME_CODE_AND_RGB[RayOutcome.UNCOMPUTED]
    code_grid[:, :] = uncomp_code
    rgb_grid[:, :] = uncomp_rgb

    counts: Counter[str] = Counter()
    total_rhs_evals = 0
    max_h_err = 0.0
    max_h_norm_err = 0.0
    max_q_err = 0.0
    oracle_mismatches = 0
    timed_out = False

    img_start = time.perf_counter()
    for row in range(height):
        for col in range(width):
            if (time.perf_counter() - img_start) >= args.max_seconds:
                timed_out = True
                break

            n_vec = camera.pixel_viewing_direction(row, col)
            ph = initialize_camera_photon(frame, n_vec)
            res = trace_null_geodesic(ph, chi, solver_cfg)
            oracle = kerr_radial_potential_predict(ph, chi)

            code_val, rgb_val, _ = OUTCOME_CODE_AND_RGB[res.outcome]
            code_grid[row, col] = code_val
            rgb_grid[row, col] = rgb_val
            counts[res.outcome.value] += 1
            total_rhs_evals += res.rhs_evaluations
            max_h_err = max(max_h_err, res.max_abs_hamiltonian_error)
            max_h_norm_err = max(max_h_norm_err, res.max_normalized_hamiltonian_error)
            max_q_err = max(max_q_err, res.max_scaled_carter_error)
            if res.outcome in (
                RayOutcome.CAPTURED_NEAR_HORIZON,
                RayOutcome.ESCAPED_BACKGROUND,
            ) and res.outcome != oracle.predicted_outcome:
                oracle_mismatches += 1
        if timed_out:
            break

    img_elapsed = time.perf_counter() - img_start
    uncomputed_pixels = int(np.sum(code_grid == uncomp_code))
    if uncomputed_pixels > 0:
        counts[RayOutcome.UNCOMPUTED.value] = uncomputed_pixels

    upscale_factor = 8
    upscaled_rgb = _nearest_neighbor_upscale(rgb_grid, upscale_factor)

    native_png = out_dir / "diagnostic_shadow_native.png"
    enlarged_png = out_dir / f"diagnostic_shadow_nearest_{upscale_factor}x.png"
    raw_npy = out_dir / "diagnostic_shadow_classifications.npy"
    report_json = out_dir / "diagnostic_shadow_report.json"
    legend_md = out_dir / "diagnostic_shadow_legend.md"

    _write_rgb_png(native_png, rgb_grid)
    _write_rgb_png(enlarged_png, upscaled_rgb)
    np.save(raw_npy, code_grid)

    legend_entries = {
        outcome.value: {"code": code, "rgb": list(rgb), "meaning": desc}
        for outcome, (code, rgb, desc) in OUTCOME_CODE_AND_RGB.items()
    }

    report = {
        "report_type": "kerr_diagnostic_shadow_classification",
        "completed": not timed_out,
        "disclaimer": (
            "Low-resolution ray-classification diagnostic for proposed simulation parameters. "
            "Not a photorealistic render: includes no accretion disk, emission, redshift, "
            "or tone mapping."
        ),
        "true_computed_resolution": {"width": width, "height": height, "total_pixels": width * height},
        "enlarged_viewing_copy": {
            "file": enlarged_png.name,
            "width": width * upscale_factor,
            "height": height * upscale_factor,
            "method": f"{upscale_factor}x exact integer nearest-neighbor pixel replication (non-generative)",
        },
        "camera_settings": {
            "observer_type": "ZAMO_FIDO",
            "r_observer_rg": r_observer,
            "inclination_deg_from_spin_axis": inc_deg,
            "phi_observer_rad": 0.0,
            "t_observer_tg": 0.0,
            "vfov_deg": vfov_deg,
            "aspect_ratio": "16:9 (square pixels)",
            "optical_axis": "-e_(r_hat) (radially inward)",
            "screen_up": "-e_(theta_hat) (toward +z spin axis)",
            "screen_right": "+e_(phi_hat) (increasing phi; prograde approaching side is screen-left for chi > 0)",
        },
        "spacetime_parameters": {
            "parameter_status": sim_cfg.parameter_status,
            "model": sim_cfg.model,
            "mass_solar_masses": sim_cfg.mass_solar_masses,
            "dimensionless_spin_chi": chi,
        },
        "solver_settings": {
            "integrator": "scipy.integrate.solve_ivp(method='DOP853')",
            "rtol": solver_cfg.rtol,
            "atol": solver_cfg.resolved_atol().tolist(),
            "horizon_buffer_rg": solver_cfg.horizon_buffer,
            "background_radius_rg": solver_cfg.background_radius,
            "axis_buffer_rad": solver_cfg.axis_buffer,
            "max_affine_span": solver_cfg.max_affine_span,
            "max_rhs_evaluations": solver_cfg.max_rhs_evaluations,
            "wall_clock_limit_seconds": args.max_seconds,
        },
        "pilot_benchmark": pilot,
        "image_execution": {
            "elapsed_seconds": img_elapsed,
            "mean_milliseconds_per_pixel": (img_elapsed / max(1, width * height - uncomputed_pixels)) * 1000.0,
            "total_rhs_evaluations": total_rhs_evals,
            "pixel_counts": {
                "captured_near_horizon": counts.get(RayOutcome.CAPTURED_NEAR_HORIZON.value, 0),
                "escaped_background": counts.get(RayOutcome.ESCAPED_BACKGROUND.value, 0),
                "unsupported_coordinate_boundary": counts.get(
                    RayOutcome.UNSUPPORTED_COORDINATE_BOUNDARY.value, 0
                ),
                "budget_exhausted": counts.get(RayOutcome.BUDGET_EXHAUSTED.value, 0),
                "integration_failure": counts.get(RayOutcome.INTEGRATION_FAILURE.value, 0),
                "uncomputed": uncomputed_pixels,
            },
            "radial_potential_oracle_mismatches": oracle_mismatches,
            "max_abs_hamiltonian_error": max_h_err,
            "max_normalized_hamiltonian_error": max_h_norm_err,
            "max_scaled_carter_error": max_q_err,
        },
        "legend": legend_entries,
        "classification_grid_codes": code_grid.tolist(),
    }
    report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    legend_text = f"""# Diagnostic Kerr Shadow Legend

- **Completion status:** `{"COMPLETE" if not timed_out else "INCOMPLETE (wall-clock limit reached)"}`
- **True computed resolution:** `{width} × {height}` (`{width * height}` individual ray integrations; **no** analytic circle drawing or generative upscaling)
- **Enlarged viewing file (`{enlarged_png.name}`):** `{width * upscale_factor} × {height * upscale_factor}` created solely via `{upscale_factor}×` exact integer nearest-neighbor pixel replication so each computed pixel block is easy to inspect.
- **Observer & camera:** ZAMO/FIDO at `r = {r_observer} r_g`, inclination `{inc_deg}°` from the `+z` spin axis, `VFOV = {vfov_deg}°` (16:9 square pixels), looking radially inward (`-e_r`). Screen-up points toward the `+z` spin pole; screen-right points along `+e_phi`. For `chi = +0.9`, spacetime rotation approaches the camera on **screen-left** (flattening the left side of the shadow and shifting the silhouette slightly toward **screen-right**).

## Pixel Color Legend

| Code | Outcome | RGB | Plain-English Meaning | Count |
| :--- | :--- | :--- | :--- | ---: |
| `1` | `captured_near_horizon` | `(0, 0, 0)` Black | Backward-traced ray crossed the near-horizon buffer (`r_+ + {solver_cfg.horizon_buffer} r_g`) inward | {counts.get(RayOutcome.CAPTURED_NEAR_HORIZON.value, 0)} |
| `2` | `escaped_background` | `(235, 240, 245)` Light gray-white | Backward-traced ray escaped outward across the finite background sphere (`r = {solver_cfg.background_radius} r_g`) | {counts.get(RayOutcome.ESCAPED_BACKGROUND.value, 0)} |
| `3` | `unsupported_coordinate_boundary` | `(0, 200, 220)` Cyan | Ray approached the polar-axis coordinate guard (`theta` within `{solver_cfg.axis_buffer}` rad of `0` or `pi`) | {counts.get(RayOutcome.UNSUPPORTED_COORDINATE_BOUNDARY.value, 0)} |
| `4` | `budget_exhausted` | `(255, 190, 0)` Amber | Unresolved ray — exhausted affine span or RHS evaluation limit | {counts.get(RayOutcome.BUDGET_EXHAUSTED.value, 0)} |
| `5` | `integration_failure` | `(230, 30, 50)` Red | Numerical ODE integration error | {counts.get(RayOutcome.INTEGRATION_FAILURE.value, 0)} |
| `0` | `uncomputed` | `(180, 0, 200)` Magenta | Pixel not traced before wall-clock timeout | {uncomputed_pixels} |

*Scope note: This diagnostic image verifies backward null-geodesic capture vs. escape classification only. It includes no accretion disk, radiative transfer, Doppler/gravitational frequency shifts, lens flare, or artistic tone mapping.*
"""
    legend_md.write_text(legend_text, encoding="utf-8")

    print(f"\n=== DIAGNOSTIC SHADOW IMAGE ({width}x{height}, completed={not timed_out}) ===")
    print(
        f"Elapsed: {img_elapsed:.3f} s ({report['image_execution']['mean_milliseconds_per_pixel']:.2f} ms/pixel), "  # type: ignore[index]
        f"total RHS evals={total_rhs_evals}, oracle mismatches={oracle_mismatches}"
    )
    print(f"Pixel counts: {report['image_execution']['pixel_counts']}")  # type: ignore[index]
    print(
        f"Max |H| error={max_h_err:.3e}, Max scaled Carter Q error={max_q_err:.3e}"
    )
    print("Saved files in output/:")
    print(f"  - output/{native_png.name} (true {width}x{height} resolution)")
    print(f"  - output/{enlarged_png.name} ({upscale_factor}x nearest-neighbor viewing copy)")
    print(f"  - output/{raw_npy.name}")
    print(f"  - output/{report_json.name}")
    print(f"  - output/{legend_md.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
