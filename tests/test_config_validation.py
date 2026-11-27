"""Regression tests for strict pre-conversion configuration validation."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from beyond_the_event_horizon.config import (
    Resolution,
    calculate_total_frames,
    default_config_path,
    load_simulation_config,
)


def _valid_payload() -> dict[str, Any]:
    return {
        "parameter_status": "proposed_simulation_parameters",
        "scientific_note": "Proposed modeling choices only; NOT observational measurements.",
        "black_hole": {
            "model": "Kerr",
            "mass_solar_masses": 100_000_000,
            "dimensionless_spin": 0.9,
        },
        "observer": {
            "inclination_deg_from_spin_axis": 60.0,
        },
        "render": {
            "preview_resolution": {"width": 320, "height": 180},
            "target_resolution": {
                "width": 3840,
                "height": 2160,
                "requires_benchmarking": True,
            },
            "fps": 24,
            "duration_seconds": 30,
        },
    }


def _write_json(tmp_path: Path, payload: Any, name: str = "cfg.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(payload, allow_nan=True), encoding="utf-8")
    return path


@pytest.mark.parametrize("spin", [-0.999, -0.9, -0.5, 0.0, 0.5, 0.9, 0.999])
def test_signed_non_extremal_spins_are_accepted(tmp_path: Path, spin: float) -> None:
    payload = _valid_payload()
    payload["black_hole"]["dimensionless_spin"] = spin
    cfg = load_simulation_config(_write_json(tmp_path, payload))
    assert cfg.dimensionless_spin == pytest.approx(spin)


@pytest.mark.parametrize(
    "bad_mass",
    [0, 0.0, -1, -1e8, float("nan"), float("inf"), float("-inf"), True, False, "100000000", None],
)
def test_invalid_mass_values_are_rejected(tmp_path: Path, bad_mass: Any) -> None:
    payload = _valid_payload()
    payload["black_hole"]["mass_solar_masses"] = bad_mass
    with pytest.raises(ValueError, match="mass_solar_masses"):
        load_simulation_config(_write_json(tmp_path, payload))


@pytest.mark.parametrize(
    "bad_spin",
    [-1.0, 1.0, -1.01, 1.01, -5.0, 2.0, float("nan"), float("inf"), float("-inf"), True, False, "0.9", None],
)
def test_invalid_spin_values_are_rejected(tmp_path: Path, bad_spin: Any) -> None:
    payload = _valid_payload()
    payload["black_hole"]["dimensionless_spin"] = bad_spin
    with pytest.raises(ValueError, match="dimensionless_spin"):
        load_simulation_config(_write_json(tmp_path, payload))


@pytest.mark.parametrize(
    "bad_inclination",
    [-0.001, -45.0, 180.001, 270.0, float("nan"), float("inf"), float("-inf"), True, False, "60", None],
)
def test_invalid_inclination_values_are_rejected(tmp_path: Path, bad_inclination: Any) -> None:
    payload = _valid_payload()
    payload["observer"]["inclination_deg_from_spin_axis"] = bad_inclination
    with pytest.raises(ValueError, match="inclination_deg_from_spin_axis"):
        load_simulation_config(_write_json(tmp_path, payload))


@pytest.mark.parametrize("bad_int", [24.5, 24.0, 0, -24, True, False, "24", None])
def test_fractional_boolean_and_nonpositive_integers_rejected_for_fps_and_duration(
    tmp_path: Path,
    bad_int: Any,
) -> None:
    payload_fps = _valid_payload()
    payload_fps["render"]["fps"] = bad_int
    with pytest.raises(ValueError, match="fps"):
        load_simulation_config(_write_json(tmp_path, payload_fps, "fps.json"))

    payload_dur = _valid_payload()
    payload_dur["render"]["duration_seconds"] = bad_int
    with pytest.raises(ValueError, match="duration_seconds"):
        load_simulation_config(_write_json(tmp_path, payload_dur, "dur.json"))

    with pytest.raises(ValueError):
        calculate_total_frames(bad_int, 30)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        calculate_total_frames(24, bad_int)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_dim", [320.5, 320.0, 0, -320, True, False, "320", None])
def test_fractional_boolean_and_nonpositive_dimensions_rejected(
    tmp_path: Path,
    bad_dim: Any,
) -> None:
    payload = copy.deepcopy(_valid_payload())
    payload["render"]["preview_resolution"]["width"] = bad_dim
    with pytest.raises(ValueError, match="preview_resolution.width"):
        load_simulation_config(_write_json(tmp_path, payload))

    with pytest.raises(ValueError):
        Resolution(width=bad_dim, height=180).validate("preview")  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_flag", [1, 0, "true", "false", None])
def test_requires_benchmarking_must_be_strict_boolean(tmp_path: Path, bad_flag: Any) -> None:
    payload = _valid_payload()
    payload["render"]["target_resolution"]["requires_benchmarking"] = bad_flag
    with pytest.raises(ValueError, match="requires_benchmarking"):
        load_simulation_config(_write_json(tmp_path, payload))


def test_missing_fields_and_invalid_model_produce_clear_errors(tmp_path: Path) -> None:
    missing = _valid_payload()
    del missing["black_hole"]["dimensionless_spin"]
    with pytest.raises(ValueError, match="black_hole.dimensionless_spin"):
        load_simulation_config(_write_json(tmp_path, missing, "missing.json"))

    wrong_model = _valid_payload()
    wrong_model["black_hole"]["model"] = "Schwarzschild"
    with pytest.raises(ValueError, match="Unsupported black-hole model"):
        load_simulation_config(_write_json(tmp_path, wrong_model, "model.json"))


def test_explicit_config_path_works_from_different_working_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outside_dir = tmp_path / "elsewhere"
    outside_dir.mkdir()
    custom_cfg_dir = tmp_path / "custom_configs"
    custom_cfg_dir.mkdir()

    payload = _valid_payload()
    payload["black_hole"]["dimensionless_spin"] = -0.75
    explicit_file = _write_json(custom_cfg_dir, payload, "explicit_kerr.json")

    repo_cfg = default_config_path()
    assert repo_cfg.is_file()

    monkeypatch.chdir(outside_dir)
    loaded_explicit = load_simulation_config(explicit_file)
    assert loaded_explicit.dimensionless_spin == pytest.approx(-0.75)
    assert loaded_explicit.total_frames == 720

    loaded_repo = load_simulation_config(repo_cfg)
    assert loaded_repo.dimensionless_spin == pytest.approx(0.9)

    with pytest.raises(FileNotFoundError):
        load_simulation_config(outside_dir / "nonexistent.json")
