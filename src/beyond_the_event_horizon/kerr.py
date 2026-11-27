"""Exterior non-extremal Kerr spacetime geometry in Boyer-Lindquist coordinates.

Conventions (see ``docs/mathematical_model.md`` and ``docs/references.md``):
- Coordinates: Boyer-Lindquist ``(t, r, theta, phi)`` ordered as ``(0, 1, 2, 3)``.
- Metric signature: ``(-, +, +, +)``.
- Normalized length and time units: ``r_g = G M / c^2`` and ``t_g = G M / c^3``,
  so normalized mass is unity and normalized spin length ``a / r_g`` equals
  dimensionless spin ``chi = c J / (G M^2)``.
- Angles ``theta`` and ``phi`` are in radians; metric outputs are 4x4 float64 arrays.
- Supported spin domain: non-extremal ``abs(chi) < 1``.
- Full metric and inverse metric require the exterior off-axis chart
  ``r > r_plus(chi)`` and ``0 < theta < pi`` with no singular-denominator clamping.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import scipy.constants as _sc

# Exact by the 2019 SI definition of the metre and second (CODATA 2022 via scipy.constants).
SPEED_OF_LIGHT_M_PER_S: float = float(_sc.c)

# Empirical CODATA 2022 Newtonian constant of gravitation (NOT exact: 1-sigma uncertainty 1.5e-15).
GRAVITATIONAL_CONSTANT_SI: float = float(_sc.G)
GRAVITATIONAL_CONSTANT_SI_UNCERTAINTY: float = float(
    _sc.physical_constants["Newtonian constant of gravitation"][2]
)

# Adopted nominal solar mass parameter (GM)_sun^N from IAU 2015 Resolution B3
# (Prsa et al. 2016, AJ 152, 41). Used as the standard astronomical convention
# for converting nominal solar masses into SI gravitational parameter GM; not an
# exact fundamental constant of nature.
IAU_2015_NOMINAL_GM_SUN_M3_S2: float = 1.3271244e20


def _require_finite_scalar(value: Any, name: str) -> float:
    """Validate that ``value`` is a finite real scalar (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise ValueError(
            f"{name} must be a finite real number (booleans and non-numeric types are rejected), "
            f"got {value!r}."
        )
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be finite (not NaN or infinity), got {value!r}.")
    return scalar


def validate_mass(mass: Any, name: str = "mass") -> float:
    """Validate a strictly positive, finite real black-hole mass."""
    m = _require_finite_scalar(mass, name)
    if m <= 0.0:
        raise ValueError(f"{name} must be strictly positive (> 0), got {mass!r}.")
    return m


def validate_spin(chi: Any) -> float:
    """Validate dimensionless Kerr spin ``chi`` in the non-extremal domain ``abs(chi) < 1``."""
    spin = _require_finite_scalar(chi, "chi")
    if not (-1.0 < spin < 1.0):
        raise ValueError(
            f"Dimensionless spin chi must satisfy abs(chi) < 1.0 (non-extremal Kerr), got {chi!r}."
        )
    return spin


def validate_polar_angle(theta: Any, *, allow_poles: bool = False) -> float:
    """Validate Boyer-Lindquist polar angle ``theta`` in radians."""
    angle = _require_finite_scalar(theta, "theta")
    if allow_poles:
        if not (0.0 <= angle <= math.pi):
            raise ValueError(f"Polar angle theta must lie in [0, pi] radians, got {theta!r}.")
        return angle

    if not (0.0 < angle < math.pi):
        raise ValueError(
            "Polar angle theta must lie strictly inside (0, pi) radians for Boyer-Lindquist "
            f"metric evaluation (coordinate singularity on the rotation axis), got {theta!r}."
        )
    if math.sin(angle) <= 0.0:
        raise ValueError(
            f"sin(theta) vanished or underflowed in float64 at theta={theta!r}; cannot evaluate metric."
        )
    return angle


def gravitational_radius_meters(mass_solar_masses: float) -> float:
    """Return gravitational length scale ``r_g = G M / c^2`` in metres for nominal solar masses.

    Uses IAU 2015 Resolution B3 nominal ``(GM)_sun^N = 1.3271244e20 m^3 s^-2`` and
    exact SI ``c = 299792458 m s^-1``.
    """
    m_solar = validate_mass(mass_solar_masses, "mass_solar_masses")
    gm = m_solar * IAU_2015_NOMINAL_GM_SUN_M3_S2
    return gm / (SPEED_OF_LIGHT_M_PER_S * SPEED_OF_LIGHT_M_PER_S)


def gravitational_time_seconds(mass_solar_masses: float) -> float:
    """Return gravitational time scale ``t_g = G M / c^3`` in seconds for nominal solar masses.

    Uses IAU 2015 Resolution B3 nominal ``(GM)_sun^N = 1.3271244e20 m^3 s^-2`` and
    exact SI ``c = 299792458 m s^-1``.
    """
    m_solar = validate_mass(mass_solar_masses, "mass_solar_masses")
    gm = m_solar * IAU_2015_NOMINAL_GM_SUN_M3_S2
    return gm / (SPEED_OF_LIGHT_M_PER_S**3)


def gravitational_radius_from_kg(mass_kg: float) -> float:
    """Return ``r_g = G M / c^2`` in metres for SI mass ``mass_kg`` using CODATA 2022 ``G``."""
    m_kg = validate_mass(mass_kg, "mass_kg")
    return (GRAVITATIONAL_CONSTANT_SI * m_kg) / (SPEED_OF_LIGHT_M_PER_S * SPEED_OF_LIGHT_M_PER_S)


def gravitational_time_from_kg(mass_kg: float) -> float:
    """Return ``t_g = G M / c^3`` in seconds for SI mass ``mass_kg`` using CODATA 2022 ``G``."""
    m_kg = validate_mass(mass_kg, "mass_kg")
    return (GRAVITATIONAL_CONSTANT_SI * m_kg) / (SPEED_OF_LIGHT_M_PER_S**3)


def spin_length_meters(mass_solar_masses: float, chi: float) -> float:
    """Return signed dimensional Kerr spin length ``a = J / (M c) = chi * r_g`` in metres."""
    r_g = gravitational_radius_meters(mass_solar_masses)
    spin = validate_spin(chi)
    return spin * r_g


def kerr_sigma(r: float, theta: float, chi: float) -> float:
    """Return normalized ``Sigma = r^2 + chi^2 cos(theta)^2``."""
    r_val = _require_finite_scalar(r, "r")
    theta_val = validate_polar_angle(theta, allow_poles=True)
    spin = validate_spin(chi)
    cos_t = math.cos(theta_val)
    return r_val * r_val + (spin * cos_t) * (spin * cos_t)


def kerr_delta(r: float, chi: float) -> float:
    """Return normalized ``Delta = r^2 - 2r + chi^2``."""
    r_val = _require_finite_scalar(r, "r")
    spin = validate_spin(chi)
    return r_val * r_val - 2.0 * r_val + spin * spin


def outer_horizon_radius(chi: float) -> float:
    """Return normalized outer event horizon coordinate radius ``r_+ / r_g = 1 + sqrt(1 - chi^2)``."""
    spin = validate_spin(chi)
    return 1.0 + math.sqrt(1.0 - spin * spin)


def outer_stationary_limit_radius(theta: float, chi: float) -> float:
    """Return normalized outer stationary-limit radius ``r_E^+(theta) / r_g``.

    Defined by ``g_tt = 0`` -> ``1 + sqrt(1 - chi^2 cos(theta)^2)``.
    Valid on the closed polar interval ``theta in [0, pi]``, including the rotation axis.
    """
    theta_val = validate_polar_angle(theta, allow_poles=True)
    spin = validate_spin(chi)
    cos_t = math.cos(theta_val)
    return 1.0 + math.sqrt(1.0 - (spin * cos_t) * (spin * cos_t))


def validate_exterior_coordinates(
    r: Any,
    theta: Any,
    chi: Any,
    *,
    t: Any = 0.0,
    phi: Any = 0.0,
) -> tuple[float, float, float, float, float]:
    """Validate coordinates ``(t, r, theta, phi)`` and spin ``chi`` for exterior metric evaluation."""
    t_val = _require_finite_scalar(t, "t")
    r_val = _require_finite_scalar(r, "r")
    theta_val = validate_polar_angle(theta, allow_poles=False)
    phi_val = _require_finite_scalar(phi, "phi")
    spin = validate_spin(chi)

    r_plus = 1.0 + math.sqrt(1.0 - spin * spin)
    if r_val <= r_plus:
        raise ValueError(
            f"Normalized radius r={r_val!r} must lie strictly outside the outer event horizon "
            f"r_+={r_plus:.16g} in Boyer-Lindquist coordinates."
        )

    delta = r_val * r_val - 2.0 * r_val + spin * spin
    if delta <= 0.0:
        raise ValueError(
            f"Delta={delta!r} is non-positive in float64 at r={r_val!r}, chi={spin!r} "
            "(too close to the horizon coordinate singularity)."
        )

    return t_val, r_val, theta_val, phi_val, spin


def kerr_metric_covariant(
    r: float,
    theta: float,
    chi: float,
    *,
    t: float = 0.0,
    phi: float = 0.0,
) -> np.ndarray:
    """Return the 4x4 float64 covariant Kerr metric ``g_{mu nu}`` in ``(t, r, theta, phi)`` order."""
    _, r_val, theta_val, _, spin = validate_exterior_coordinates(r, theta, chi, t=t, phi=phi)

    sin_t = math.sin(theta_val)
    cos_t = math.cos(theta_val)
    sin2 = sin_t * sin_t
    chi2 = spin * spin
    r2 = r_val * r_val

    sigma = r2 + chi2 * (cos_t * cos_t)
    delta = r2 - 2.0 * r_val + chi2

    g_tt = -(1.0 - (2.0 * r_val) / sigma)
    g_tphi = -(2.0 * r_val * spin * sin2) / sigma
    g_rr = sigma / delta
    g_thth = sigma
    g_phph = (r2 + chi2 + (2.0 * r_val * chi2 * sin2) / sigma) * sin2

    g = np.zeros((4, 4), dtype=np.float64)
    g[0, 0] = g_tt
    g[0, 3] = g_tphi
    g[3, 0] = g_tphi
    g[1, 1] = g_rr
    g[2, 2] = g_thth
    g[3, 3] = g_phph
    return g


def kerr_metric_inverse(
    r: float,
    theta: float,
    chi: float,
    *,
    t: float = 0.0,
    phi: float = 0.0,
) -> np.ndarray:
    """Return the analytic 4x4 float64 inverse Kerr metric ``g^{mu nu}`` in ``(t, r, theta, phi)`` order."""
    _, r_val, theta_val, _, spin = validate_exterior_coordinates(r, theta, chi, t=t, phi=phi)

    sin_t = math.sin(theta_val)
    cos_t = math.cos(theta_val)
    sin2 = sin_t * sin_t
    chi2 = spin * spin
    r2 = r_val * r_val

    sigma = r2 + chi2 * (cos_t * cos_t)
    delta = r2 - 2.0 * r_val + chi2
    r2_plus_chi2 = r2 + chi2
    big_a = r2_plus_chi2 * r2_plus_chi2 - chi2 * delta * sin2
    sigma_delta = sigma * delta

    g_inv = np.zeros((4, 4), dtype=np.float64)
    g_inv[0, 0] = -big_a / sigma_delta
    g_inv_tphi = -(2.0 * r_val * spin) / sigma_delta
    g_inv[0, 3] = g_inv_tphi
    g_inv[3, 0] = g_inv_tphi
    g_inv[1, 1] = delta / sigma
    g_inv[2, 2] = 1.0 / sigma
    g_inv[3, 3] = (delta - chi2 * sin2) / (sigma_delta * sin2)
    return g_inv
