"""Configuration loading and strict pre-conversion parameter validation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a JSON object / mapping, got {type(value).__name__}.")
    return value


def _require_field(mapping: Mapping[str, Any], key: str, parent_label: str) -> Any:
    if key not in mapping:
        raise ValueError(f"Missing required configuration field '{parent_label}.{key}'.")
    return mapping[key]


def _require_non_empty_str(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string, got {value!r}.")
    return value


def _require_bool(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be a boolean (true/false), got {value!r}.")
    return value


def _require_finite_real(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"{label} must be a finite real number (booleans and non-numbers are not allowed), "
            f"got {value!r}."
        )
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite (not NaN or infinity), got {value!r}.")
    return result


def _require_positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"{label} must be an exact integer (booleans and fractional/float values are not allowed), "
            f"got {value!r}."
        )
    if value <= 0:
        raise ValueError(f"{label} must be a positive integer (> 0), got {value!r}.")
    return value


@dataclass(frozen=True)
class Resolution:
    width: int
    height: int

    def validate(self, label: str = "resolution") -> None:
        _require_positive_int(self.width, f"{label}.width")
        _require_positive_int(self.height, f"{label}.height")


@dataclass(frozen=True)
class SimulationConfig:
    parameter_status: str
    scientific_note: str
    model: str
    mass_solar_masses: float
    dimensionless_spin: float
    inclination_deg_from_spin_axis: float
    preview_resolution: Resolution
    target_resolution: Resolution
    target_requires_benchmarking: bool
    fps: int
    duration_seconds: int

    @property
    def total_frames(self) -> int:
        return calculate_total_frames(self.fps, self.duration_seconds)

    def validate(self) -> None:
        _require_non_empty_str(self.parameter_status, "parameter_status")
        if self.parameter_status != "proposed_simulation_parameters":
            raise ValueError(
                "Configuration must explicitly mark parameters as 'proposed_simulation_parameters'."
            )
        _require_non_empty_str(self.scientific_note, "scientific_note")
        _require_non_empty_str(self.model, "black_hole.model")
        if self.model != "Kerr":
            raise ValueError(f"Unsupported black-hole model: {self.model!r}.")

        mass = _require_finite_real(self.mass_solar_masses, "black_hole.mass_solar_masses")
        if mass <= 0.0:
            raise ValueError(
                f"black_hole.mass_solar_masses must be strictly positive (> 0), got {self.mass_solar_masses!r}."
            )

        spin = _require_finite_real(self.dimensionless_spin, "black_hole.dimensionless_spin")
        if not (-1.0 < spin < 1.0):
            raise ValueError(
                "black_hole.dimensionless_spin must satisfy abs(chi) < 1.0 for supported "
                f"non-extremal Kerr black holes, got {self.dimensionless_spin!r}."
            )

        inclination = _require_finite_real(
            self.inclination_deg_from_spin_axis,
            "observer.inclination_deg_from_spin_axis",
        )
        if not (0.0 <= inclination <= 180.0):
            raise ValueError(
                "observer.inclination_deg_from_spin_axis must lie within [0.0, 180.0] degrees, "
                f"got {self.inclination_deg_from_spin_axis!r}."
            )

        if not isinstance(self.preview_resolution, Resolution):
            raise ValueError("render.preview_resolution must be a Resolution instance.")
        self.preview_resolution.validate("render.preview_resolution")

        if not isinstance(self.target_resolution, Resolution):
            raise ValueError("render.target_resolution must be a Resolution instance.")
        self.target_resolution.validate("render.target_resolution")

        _require_bool(
            self.target_requires_benchmarking,
            "render.target_resolution.requires_benchmarking",
        )
        _require_positive_int(self.fps, "render.fps")
        _require_positive_int(self.duration_seconds, "render.duration_seconds")


def calculate_total_frames(fps: int, duration_seconds: int) -> int:
    """Return total frame count for strictly validated positive integer fps and duration."""
    valid_fps = _require_positive_int(fps, "fps")
    valid_duration = _require_positive_int(duration_seconds, "duration_seconds")
    return valid_fps * valid_duration


def default_config_path() -> Path:
    """Return the default path to ``config/simulation_proposed.json``.

    Search order:
    1. ``<package_dir>/../../config/simulation_proposed.json`` — resolves the
       repository's ``config/`` directory when running from a source checkout
       or editable installation (``pip install -e .``), independent of the
       current working directory.
    2. ``<cwd>/config/simulation_proposed.json`` — fallback relative to the
       caller's current working directory.

    Note: A non-editable wheel install does not bundle repository configuration
    files as package data; callers running outside the repository tree in a
    non-editable installation should supply an explicit ``config_path``.
    """
    repo_relative = Path(__file__).resolve().parents[2] / "config" / "simulation_proposed.json"
    if repo_relative.is_file():
        return repo_relative
    return Path.cwd() / "config" / "simulation_proposed.json"


def load_simulation_config(config_path: Path | str | None = None) -> SimulationConfig:
    """Load and validate simulation configuration from a UTF-8 JSON file."""
    path = Path(config_path) if config_path is not None else default_config_path()
    if not path.is_file():
        raise FileNotFoundError(f"Simulation configuration file not found: {path}")

    raw_parsed = json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=lambda token: float(token),
    )
    root = _require_mapping(raw_parsed, "root")
    parameter_status = _require_non_empty_str(
        _require_field(root, "parameter_status", "root"),
        "parameter_status",
    )
    scientific_note = _require_non_empty_str(
        _require_field(root, "scientific_note", "root"),
        "scientific_note",
    )

    bh = _require_mapping(_require_field(root, "black_hole", "root"), "black_hole")
    obs = _require_mapping(_require_field(root, "observer", "root"), "observer")
    render = _require_mapping(_require_field(root, "render", "root"), "render")

    preview = _require_mapping(
        _require_field(render, "preview_resolution", "render"),
        "render.preview_resolution",
    )
    target = _require_mapping(
        _require_field(render, "target_resolution", "render"),
        "render.target_resolution",
    )

    cfg = SimulationConfig(
        parameter_status=parameter_status,
        scientific_note=scientific_note,
        model=_require_non_empty_str(_require_field(bh, "model", "black_hole"), "black_hole.model"),
        mass_solar_masses=_require_finite_real(
            _require_field(bh, "mass_solar_masses", "black_hole"),
            "black_hole.mass_solar_masses",
        ),
        dimensionless_spin=_require_finite_real(
            _require_field(bh, "dimensionless_spin", "black_hole"),
            "black_hole.dimensionless_spin",
        ),
        inclination_deg_from_spin_axis=_require_finite_real(
            _require_field(obs, "inclination_deg_from_spin_axis", "observer"),
            "observer.inclination_deg_from_spin_axis",
        ),
        preview_resolution=Resolution(
            width=_require_positive_int(
                _require_field(preview, "width", "render.preview_resolution"),
                "render.preview_resolution.width",
            ),
            height=_require_positive_int(
                _require_field(preview, "height", "render.preview_resolution"),
                "render.preview_resolution.height",
            ),
        ),
        target_resolution=Resolution(
            width=_require_positive_int(
                _require_field(target, "width", "render.target_resolution"),
                "render.target_resolution.width",
            ),
            height=_require_positive_int(
                _require_field(target, "height", "render.target_resolution"),
                "render.target_resolution.height",
            ),
        ),
        target_requires_benchmarking=_require_bool(
            _require_field(target, "requires_benchmarking", "render.target_resolution"),
            "render.target_resolution.requires_benchmarking",
        ),
        fps=_require_positive_int(_require_field(render, "fps", "render"), "render.fps"),
        duration_seconds=_require_positive_int(
            _require_field(render, "duration_seconds", "render"),
            "render.duration_seconds",
        ),
    )
    cfg.validate()
    return cfg
