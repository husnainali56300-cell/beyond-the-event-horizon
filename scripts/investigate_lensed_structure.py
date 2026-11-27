"""Angular ray scans of lensed disk structure near the shadow edge, with separated sensitivity studies.

Traces dense 1D fans of real photon paths across the shadow edge of the proposed scene and
classifies contiguous runs ("segments") by ray outcome, disk face, and number of prior empty
equatorial crossings. Each numerical control (maximum step, tolerance, crossing-localization
controls, sampling density) is varied separately against one baseline, so their effects are not
mixed. A prior-crossing count is NOT used as a definition of a photon ring: it only records how
many times the ray crossed the plane (through the hole or outside the disk) before its hit.

Writes ``output/robust_adaptive/lensed_structure_scan.json`` (Git-ignored).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from beyond_the_event_horizon import (
    DISK_STATUS_TO_CODE,
    CODE_TO_DISK_STATUS,
    DiskRayStatus,
    GeodesicSolverConfig,
    PinholeCamera,
    ThinDiskModel,
    build_zamo_frame,
    initialize_camera_photon,
    load_simulation_config,
    trace_photons_batched,
)
from beyond_the_event_horizon.provenance import provenance_record

HIT = DISK_STATUS_TO_CODE[DiskRayStatus.DISK_HIT]
SCAN_LINES = {  # screen polar angle (rad) -> alpha range (rad) spanning the shadow edge
    "left_approaching_edge": (math.pi, 0.0290, 0.0420),
    "upper_left_indirect_region": (2.79, 0.0290, 0.0420),
    "right_receding_edge": (0.0, 0.0640, 0.0780),
}
N_RAYS = 3001


def segments(alpha: np.ndarray, out: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    status = out["status_codes"]
    side = np.where(status == HIT, out["surface_side_code"], 0)
    prior = np.where(status == HIT, out["prior_equatorial_crossings"], -1)
    label = list(zip(status.tolist(), side.tolist(), prior.tolist()))
    segs: list[dict[str, Any]] = []
    start = 0
    for i in range(1, len(label) + 1):
        if i == len(label) or label[i] != label[start]:
            st, sd, pr = label[start]
            segs.append(
                {
                    "status": CODE_TO_DISK_STATUS[st].value,
                    "surface": {1: "north_top", -1: "south_bottom", 0: None}[sd],
                    "prior_crossings": pr if st == HIT else None,
                    "alpha_start_rad": float(alpha[start]),
                    "alpha_end_rad": float(alpha[i - 1]),
                    "rays": i - start,
                    "width_rad_upper_bound": float(alpha[min(i, len(alpha) - 1)] - alpha[max(start - 1, 0)]),
                }
            )
            start = i
    return segs


def compare(base: list[dict[str, Any]], other: list[dict[str, Any]]) -> dict[str, Any]:
    key = lambda s: (s["status"], s["surface"], s["prior_crossings"])  # noqa: E731
    same_sequence = [key(s) for s in base] == [key(s) for s in other]
    shift = (
        max(abs(a["alpha_start_rad"] - b["alpha_start_rad"]) for a, b in zip(base, other))
        if same_sequence
        else None
    )
    return {"same_segment_sequence": same_sequence, "segments": len(other), "max_boundary_shift_rad": shift}


def main() -> int:
    sim = load_simulation_config()
    chi, inc = sim.dimensionless_spin, sim.inclination_deg_from_spin_axis
    disk = ThinDiskModel(chi=chi, orbital_sense=1, r_out_rg=30.0)
    r_in = float(disk.r_in_rg)  # type: ignore[arg-type]
    frame = build_zamo_frame(100.0, math.radians(inc), chi)
    base_cfg = GeodesicSolverConfig(rtol=1e-10, background_radius=1000.0)
    spacing = None
    report: dict[str, Any] = {
        "report_type": "lensed_structure_angular_scans",
        "provenance_at_start": provenance_record(Path(__file__).resolve().parents[1], [Path(__file__).resolve()]),
        "scene": {"spin_chi": chi, "inclination_deg": inc, "r_observer_rg": 100.0, "disk_r_in_rg": r_in, "disk_r_out_rg": 30.0},
        "pixel_angular_size_rad_for_vfov_24deg": {
            f"{h}_rows": math.radians(24.0) / h for h in (18, 36, 72, 180, 1080, 2160)
        },
        "lines": {},
    }
    for name, (polar, a0, a1) in SCAN_LINES.items():
        alpha = np.linspace(a0, a1, N_RAYS)
        spacing = float(alpha[1] - alpha[0])
        photons = [initialize_camera_photon(frame, PinholeCamera.direction_from_sky_angles(a, polar)) for a in alpha]
        t0 = time.perf_counter()
        base_out = trace_photons_batched(photons, chi, r_in, 30.0, base_cfg)
        line: dict[str, Any] = {
            "screen_polar_rad": polar,
            "alpha_spacing_rad": spacing,
            "baseline_seconds": time.perf_counter() - t0,
            "baseline_fallback_rays": int(base_out["fallback_used"].sum()),
            "baseline_unresolved_rays": int(np.sum(base_out["status_codes"] == DISK_STATUS_TO_CODE[DiskRayStatus.UNRESOLVED_CROSSING])),
            "baseline_segments": segments(alpha, base_out),
        }
        base_segs = line["baseline_segments"]
        sens: dict[str, Any] = {}
        for label, cfg in (
            ("max_step_1.0", GeodesicSolverConfig(rtol=1e-10, max_step=1.0, background_radius=1000.0)),
            ("max_step_0.25", GeodesicSolverConfig(rtol=1e-10, max_step=0.25, background_radius=1000.0, max_rhs_evaluations=500_000)),
        ):
            sens[f"maximum_step:{label}"] = compare(base_segs, segments(alpha, trace_photons_batched(photons, chi, r_in, 30.0, cfg)))
        for rtol in (1e-8, 1e-12):
            cfg = GeodesicSolverConfig(rtol=rtol, background_radius=1000.0)
            sens[f"tolerance:rtol_{rtol:.0e}"] = compare(base_segs, segments(alpha, trace_photons_batched(photons, chi, r_in, 30.0, cfg)))
        for kw in ({"localization_max_iter": 10}, {"localization_max_iter": 80}, {"schedule_residual_tol_rad": 1e-9}, {"fallback": False}):
            out = trace_photons_batched(photons, chi, r_in, 30.0, base_cfg, **kw)
            sens["localization:" + ",".join(f"{k}={v}" for k, v in kw.items())] = compare(base_segs, segments(alpha, out))
        for stride in (4, 16, 64):
            sub = {k: v[::stride] for k, v in base_out.items()}
            sub_segs = segments(alpha[::stride], sub)
            seen = {(s["status"], s["surface"], s["prior_crossings"]) for s in sub_segs}
            missed = [s for s in base_segs if (s["status"], s["surface"], s["prior_crossings"]) not in seen]
            sens[f"sampling_density:every_{stride}th_ray(spacing_{stride * spacing:.2e}_rad)"] = {
                "segments": len(sub_segs),
                "segment_kinds_missed": [
                    {k: s[k] for k in ("status", "surface", "prior_crossings", "rays", "width_rad_upper_bound")} for s in missed
                ],
            }
        line["separate_sensitivity_studies"] = sens
        report["lines"][name] = line
        print(name, "segments:", [(s["status"][:4], s["surface"], s["prior_crossings"], s["rays"]) for s in base_segs], flush=True)

    prov_end = provenance_record(Path(__file__).resolve().parents[1], [Path(__file__).resolve()])
    report["provenance_at_end"] = prov_end
    report["working_tree_changed_during_run"] = (
        report["provenance_at_start"]["git"] != prov_end["git"]
        or report["provenance_at_start"]["source_fingerprints"] != prov_end["source_fingerprints"]
    )
    out_dir = Path(__file__).resolve().parents[1] / "output" / "robust_adaptive"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "lensed_structure_scan.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("wrote lensed_structure_scan.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
