# beyond-the-event-horizon
A scientifically grounded, cinematic black-hole simulation using general relativity, Kerr spacetime, gravitational ray tracing and astrophysical rendering.

## Current Stage: Validated Light-Ray Tracing & Diagnostic Shadow

This repository contains the project setup, strict configuration validation, exterior non-extremal Kerr metric ($|\chi| < 1$) in Boyer–Lindquist coordinates, local ZAMO/FIDO observer frame, pinhole diagnostic camera, double-precision `DOP853` Hamiltonian null-geodesic solver, analytical Schwarzschild/Kerr shadow verification tests, and a low-resolution CPU diagnostic shadow generator. **No accretion-disk model, GPU backend, camera animation, or video renderer has been implemented yet.**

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

- `src/beyond_the_event_horizon/` — Installable Python package (`config.py`, `kerr.py`, `observer.py`, and `geodesics.py`)
- `config/` — Proposed simulation and output target configuration (UTF-8 JSON)
- `scripts/` — Environment check, Kerr metric diagnostic, and pilot benchmark / diagnostic shadow generator (`render_diagnostic_shadow.py`)
- `tests/` — Setup, configuration, Kerr geometry, ZAMO/camera, and geodesic/shadow verification suites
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
.\.venv\Scripts\python.exe scripts\check_environment.py
```

