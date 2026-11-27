# beyond-the-event-horizon
A scientifically grounded, cinematic black-hole simulation using general relativity, Kerr spacetime, gravitational ray tracing and astrophysical rendering.

## Current Stage: Robust Disk Intersections & Real Adaptive Rendering

This repository contains the project setup, strict configuration validation, exterior non-extremal Kerr metric ($|\chi| < 1$) in Boyer–Lindquist coordinates, local ZAMO/FIDO observer frame, pinhole diagnostic cameras, double-precision `DOP853` Hamiltonian null-geodesic solver, diagnostic shadow renderer, idealized Novikov–Thorne / Page–Thorne thin-disk orbital and thermal emission model, equatorial ray–disk intersections with reusable geometry transfer maps, relativistic Doppler/gravitational frequency shifts, a low-resolution first-light diagnostic renderer, a process-parallel option for the trusted scalar reference tracer, a separately validated batched (NumPy-vectorized) DOP853 tracer whose equatorial crossings are counted exactly from the Kerr polar-motion schedule in Mino time (with explicit fallback and unresolved outcomes), code-fingerprinted cache invalidation covering crossing controls, and a selective adaptive renderer that traces only the rays it reports (bounded 320 × 180 diagnostic previews). **No GPU backend, turbulent GRMHD evolution, camera flight animation, or full-resolution video renderer has been implemented yet.**

### Proposed Simulation Parameters (Not Observational Measurements)

Stored in `config/simulation_proposed.json` as proposed modeling values for upcoming development and benchmarking:

- **Spacetime model:** Kerr (rotating black hole)
- **Mass:** 100,000,000 solar masses
- **Dimensionless spin ($a_*$):** 0.9
- **Observer inclination:** 60° from the spin axis
- **Low-resolution preview:** 320 × 180
- **Final resolution target:** 3840 × 2160 (4K target — subject to hardware benchmarking, not guaranteed)
- **Frame rate & duration:** 24 fps × 30 s = 720 frames

## Directory Layout

- `src/beyond_the_event_horizon/` — Installable Python package (`config.py`, `kerr.py`, `observer.py`, `geodesics.py`, `disk.py`, `transfer.py`, `batch.py`, `sampling.py`, `adaptive.py`, and `provenance.py`)
- `config/` — Proposed simulation and output target configuration (UTF-8 JSON)
- `scripts/` — Environment check, Kerr metric diagnostic, diagnostic shadow generator (`render_diagnostic_shadow.py`), thin-disk first-light generator (`render_thin_disk_first_light.py`), measured rendering benchmark (`benchmark_rendering.py`), lensed-structure angular scans (`investigate_lensed_structure.py`), bounded adaptive preview (`render_adaptive_preview.py`), and engine-version cost comparison (`compare_engine_versions.py`)
- `tests/` — Setup, configuration, Kerr geometry, ZAMO/camera, geodesic/shadow, thin-disk emission, disk ray-tracing/cache, rendering-engineering (cache invalidation, engine agreement, sampling convergence), robust-crossing, and adaptive-rendering verification suites
- `docs/` — Scope, verified references (`references.md`), mathematical conventions (`mathematical_model.md`), and model limitations (`assumptions.md`)
- `output/` — Local output folder (generated contents ignored by Git)
- `AGENTS.md` — Project safety rules, zero-paid-service policy, and scientific verification standards

## Local Setup & Verification (Windows)

Run directly with the virtual environment interpreter (no PowerShell execution-policy changes required):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe scripts\kerr_diagnostic_report.py
.\.venv\Scripts\python.exe scripts\render_diagnostic_shadow.py --pilot-only
.\.venv\Scripts\python.exe scripts\render_diagnostic_shadow.py
.\.venv\Scripts\python.exe scripts\render_thin_disk_first_light.py --pilot-only
.\.venv\Scripts\python.exe scripts\render_thin_disk_first_light.py
.\.venv\Scripts\python.exe scripts\benchmark_rendering.py
.\.venv\Scripts\python.exe scripts\investigate_lensed_structure.py
.\.venv\Scripts\python.exe scripts\render_adaptive_preview.py
.\.venv\Scripts\python.exe scripts\compare_engine_versions.py
.\.venv\Scripts\python.exe scripts\check_environment.py
```

