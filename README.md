# beyond-the-event-horizon
A scientifically grounded, cinematic black-hole simulation using general relativity, Kerr spacetime, gravitational ray tracing and astrophysical rendering.

## Current Stage: Project Setup

This repository currently contains the initial development scaffolding, configuration, environment verification script, and setup tests. **No physics renderer or ray tracer has been implemented yet.**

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

- `src/beyond_the_event_horizon/` — Installable Python package (`src` layout)
- `config/` — Proposed simulation and output target configuration (UTF-8 JSON)
- `scripts/` — Privacy-safe environment and tool availability check
- `tests/` — Initial setup and configuration verification tests
- `docs/` — Project scope, benchmarking strategy, and verification notes
- `output/` — Local output folder (generated contents ignored by Git)
- `AGENTS.md` — Project safety rules, zero-paid-service policy, and scientific verification standards

## Local Setup & Verification (Windows)

Run directly with the virtual environment interpreter (no PowerShell execution-policy changes required):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-build-isolation -e .
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe scripts\check_environment.py
```

