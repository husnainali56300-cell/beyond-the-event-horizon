"""Configuration loading and basic parameter validation for setup stage."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class Resolution:
    width: int
    height: int

    def validate(self, label: str) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"{label} dimensions must be positive integers.")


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
        if self.parameter_status != "proposed_simulation_parameters":
            raise ValueError(
                "Configuration must explicitly mark parameters as proposed_simulation_parameters."
            )
        if self.model != "Kerr":
            raise ValueError(f"Unsupported black-hole model: {self.model!r}")
        if self.mass_solar_masses <= 0:
            raise ValueError("Black-hole mass must be strictly positive.")
        if not (0.0 <= self.dimensionless_spin < 1.0):
            raise ValueError("Kerr dimensionless spin must satisfy 0.0 <= a* < 1.0.")
        if not (0.0 <= self.inclination_deg_from_spin_axis <= 180.0):
            raise ValueError("Observer inclination must lie between 0 and 180 degrees.")
        self.preview_resolution.validate("preview_resolution")
        self.target_resolution.validate("target_resolution")
        if self.fps <= 0:
            raise ValueError("Frame rate (fps) must be a positive integer.")
        if self.duration_seconds <= 0:
            raise ValueError("Duration (seconds) must be a positive integer.")


def calculate_total_frames(fps: int, duration_seconds: int) -> int:
    """Return total frame count for integer fps and duration in seconds."""
    if fps <= 0 or duration_seconds <= 0:
        raise ValueError("fps and duration_seconds must both be positive.")
    return int(fps) * int(duration_seconds)


def default_config_path() -> Path:
    """Return path to config/simulation_proposed.json inside the repository."""
    repo_relative = Path(__file__).resolve().parents[2] / "config" / "simulation_proposed.json"
    if repo_relative.is_file():
        return repo_relative
    return Path.cwd() / "config" / "simulation_proposed.json"


def load_simulation_config(config_path: Path | str | None = None) -> SimulationConfig:
    """Load and validate simulation configuration from a UTF-8 JSON file."""
    path = Path(config_path) if config_path is not None else default_config_path()
    raw = json.loads(path.read_text(encoding="utf-8"))

    bh = raw["black_hole"]
    obs = raw["observer"]
    render = raw["render"]
    preview = render["preview_resolution"]
    target = render["target_resolution"]

    cfg = SimulationConfig(
        parameter_status=str(raw["parameter_status"]),
        scientific_note=str(raw["scientific_note"]),
        model=str(bh["model"]),
        mass_solar_masses=float(bh["mass_solar_masses"]),
        dimensionless_spin=float(bh["dimensionless_spin"]),
        inclination_deg_from_spin_axis=float(obs["inclination_deg_from_spin_axis"]),
        preview_resolution=Resolution(
            width=int(preview["width"]),
            height=int(preview["height"]),
        ),
        target_resolution=Resolution(
            width=int(target["width"]),
            height=int(target["height"]),
        ),
        target_requires_benchmarking=bool(target["requires_benchmarking"]),
        fps=int(render["fps"]),
        duration_seconds=int(render["duration_seconds"]),
    )
    cfg.validate()
    return cfg
