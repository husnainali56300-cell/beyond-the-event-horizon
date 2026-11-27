"""Initial setup verification tests.

IMPORTANT: These tests verify package installation, configuration loading,
parameter bounds, and frame-count arithmetic only. They do NOT validate
General Relativity equations or physical accuracy.
"""

from __future__ import annotations

import importlib

import pytest

import beyond_the_event_horizon as bteh
from beyond_the_event_horizon.config import (
    calculate_total_frames,
    default_config_path,
    load_simulation_config,
)


def test_package_and_scientific_dependencies_import() -> None:
    numpy_mod = importlib.import_module("numpy")
    scipy_mod = importlib.import_module("scipy")
    assert bteh.__version__ == "0.1.0"
    assert hasattr(numpy_mod, "ndarray")
    assert hasattr(scipy_mod, "__version__")


def test_configuration_loads_from_default_path() -> None:
    path = default_config_path()
    assert path.is_file()
    cfg = load_simulation_config(path)
    assert cfg.parameter_status == "proposed_simulation_parameters"
    assert "NOT observational measurements" in cfg.scientific_note


def test_proposed_configuration_values_are_valid() -> None:
    cfg = load_simulation_config()
    assert cfg.model == "Kerr"
    assert cfg.mass_solar_masses == pytest.approx(100_000_000.0)
    assert cfg.dimensionless_spin == pytest.approx(0.9)
    assert cfg.inclination_deg_from_spin_axis == pytest.approx(60.0)
    assert (cfg.preview_resolution.width, cfg.preview_resolution.height) == (320, 180)
    assert (cfg.target_resolution.width, cfg.target_resolution.height) == (3840, 2160)
    assert cfg.target_requires_benchmarking is True
    assert cfg.fps == 24
    assert cfg.duration_seconds == 30


def test_frame_count_calculation_24fps_times_30s_is_720() -> None:
    assert calculate_total_frames(24, 30) == 720
    cfg = load_simulation_config()
    assert cfg.total_frames == 720
