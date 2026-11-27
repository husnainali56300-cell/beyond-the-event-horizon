"""Measure the runtime cost of the robust crossing engine against an earlier published batched engine.

Loads ``src/beyond_the_event_horizon/batch.py`` from a Git revision (read-only ``git show``) into a
temporary module, traces identical pixel-center photons with both engines in alternating repeats,
and records timings plus outcome agreement. Writes ``output/robust_adaptive/reliability_cost.json``.

Usage: .venv\\Scripts\\python.exe scripts\\compare_engine_versions.py [--ref 214594d] [--repeats 3]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from beyond_the_event_horizon import (
    GeodesicSolverConfig,
    ThinDiskModel,
    initialize_camera_photon,
    load_simulation_config,
    make_first_light_camera,
    trace_photons_batched,
)
from beyond_the_event_horizon.provenance import provenance_record

REPO = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default="214594d475f418c33d23c97a13c47d68e71cf158")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    source = subprocess.run(
        ["git", "-C", str(REPO), "show", f"{args.ref}:src/beyond_the_event_horizon/batch.py"],
        capture_output=True, text=True, check=True,
    ).stdout
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "batch_previous.py"
        path.write_text(source, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("batch_previous", path)
        old = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
        spec.loader.exec_module(old)  # type: ignore[union-attr]

    sim = load_simulation_config()
    chi = sim.dimensionless_spin
    disk = ThinDiskModel(chi=chi, r_out_rg=30.0)
    r_in = float(disk.r_in_rg)  # type: ignore[arg-type]
    cfg = GeodesicSolverConfig(rtol=1e-10, background_radius=1000.0)
    report = {"provenance_at_start": provenance_record(REPO, [Path(__file__).resolve()]), "previous_ref": args.ref, "repeats": args.repeats, "rtol": cfg.rtol, "workloads": {}}
    for w, h in ((64, 36), (128, 72)):
        cam = make_first_light_camera(width=w, height=h, inclination_deg=sim.inclination_deg_from_spin_axis)
        frame = cam.build_frame(chi)
        photons = [initialize_camera_photon(frame, cam.pixel_viewing_direction(r, c)) for r in range(h) for c in range(w)]
        times = {"previous": [], "robust": []}
        for _ in range(args.repeats):  # alternate to reduce drift bias
            t0 = time.perf_counter()
            o_old = old.trace_photons_batched(photons, chi, r_in, 30.0, cfg)
            times["previous"].append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            o_new = trace_photons_batched(photons, chi, r_in, 30.0, cfg)
            times["robust"].append(time.perf_counter() - t0)
        both = (o_old["status_codes"] == 1) & (o_new["status_codes"] == 1)
        report["workloads"][f"{w}x{h}"] = {
            "rays": len(photons),
            "seconds": times,
            "median_seconds": {k: statistics.median(v) for k, v in times.items()},
            "median_ratio_robust_over_previous": statistics.median(times["robust"]) / statistics.median(times["previous"]),
            "rhs_evaluations": {"previous": int(o_old["rhs_evaluations"].sum()), "robust": int(o_new["rhs_evaluations"].sum())},
            "status_mismatches": int(np.sum(o_old["status_codes"] != o_new["status_codes"])),
            "prior_crossing_mismatches": int(np.sum(o_old["prior_equatorial_crossings"] != o_new["prior_equatorial_crossings"])),
            "max_abs_hit_radius_diff_rg": float(np.max(np.abs(o_old["hit_radius_rg"][both] - o_new["hit_radius_rg"][both]))),
            "robust_fallback_rays": int(o_new["fallback_used"].sum()),
        }
        print(f"{w}x{h}", json.dumps(report["workloads"][f"{w}x{h}"]), flush=True)
    prov_end = provenance_record(REPO, [Path(__file__).resolve()])
    report["provenance_at_end"] = prov_end
    report["working_tree_changed_during_run"] = (
        report["provenance_at_start"]["git"] != prov_end["git"]
        or report["provenance_at_start"]["source_fingerprints"] != prov_end["source_fingerprints"]
    )
    out = REPO / "output" / "robust_adaptive" / "reliability_cost.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
