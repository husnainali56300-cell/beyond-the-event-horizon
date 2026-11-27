"""Core package for the beyond-the-event-horizon simulation project."""

from beyond_the_event_horizon.config import (
    Resolution,
    SimulationConfig,
    calculate_total_frames,
    default_config_path,
    load_simulation_config,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "Resolution",
    "SimulationConfig",
    "calculate_total_frames",
    "default_config_path",
    "load_simulation_config",
]
