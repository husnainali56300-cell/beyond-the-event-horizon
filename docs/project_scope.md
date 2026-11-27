# Project Scope & Benchmarking Notes

## Objective

Develop a scientifically grounded 30-second Kerr black-hole visualization at 24 frames per second (720 total frames), progressing carefully from low-resolution previews (`320 × 180`) toward a proposed `3840 × 2160` (4K) output target.

## Resolution & Performance Policy

4K ray-traced General Relativity rendering is computationally demanding on laptop-class integrated graphics and dual-core mobile CPUs. Accordingly:

1. All initial physics validation and visual previews use `320 × 180` or smaller test grids.
2. Per-frame runtime and memory usage must be benchmarked before committing to intermediate (`1280 × 720`, `1920 × 1080`) or final (`3840 × 2160`) renders.
3. No paid cloud compute or paid external services may be used.

## Parameter Provenance

All entries in `config/simulation_proposed.json` represent **proposed simulation parameters** chosen to exhibit strong relativistic features (frame dragging, asymmetric photon ring, Doppler beaming at $a_* = 0.9$ and $60^\circ$ inclination), not empirical fits to a specific astronomical object.
