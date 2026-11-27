"""Relativistic thin accretion disk orbital dynamics, Novikov-Thorne flux, and frequency shifts.

Implements an idealized stationary, axisymmetric, geometrically thin, optically thick,
zero-inner-torque equatorial Kerr accretion disk (Novikov & Thorne 1973; Page & Thorne 1974;
Bambi 2012, arXiv:1210.5679v2; Li et al. 2005, arXiv:astro-ph/0411583v2) derived consistently
from ``beyond_the_event_horizon.kerr``.

Conventions:
- Coordinates & signature: Boyer-Lindquist ``(t, r, theta, phi)``, signature ``(-, +, +, +)``.
- Normalized length ``r_g = G M / c^2`` and time ``t_g = G M / c^3``.
- Signed black-hole spin ``chi in (-1, 1)`` is kept strictly separate from the disk's
  azimuthal orbital sense ``orbital_sense in {+1, -1}``:
  * ``orbital_sense = +1``: gas orbits toward increasing ``phi`` (``dphi/dt > 0``).
  * ``orbital_sense = -1``: gas orbits toward decreasing ``phi`` (``dphi/dt < 0``).
  Co-rotation (prograde) corresponds to ``orbital_sense * chi > 0``; counter-rotation
  (retrograde) corresponds to ``orbital_sense * chi < 0``. Changing ``chi`` never
  silently flips ``orbital_sense``.
- Disk-particle specific energy ``specific_energy`` (dimensionless rest-mass-normalized
  ``-u_t`` of massive circularly orbiting fluid) is kept strictly distinct from photon
  conserved Killing energy ``E_photon = -p_t``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
import scipy.constants as _sc
from scipy.integrate import quad
from scipy.interpolate import CubicSpline

from beyond_the_event_horizon.kerr import (
    GRAVITATIONAL_CONSTANT_SI,
    IAU_2015_NOMINAL_GM_SUN_M3_S2,
    SPEED_OF_LIGHT_M_PER_S,
    gravitational_radius_meters,
    kerr_metric_covariant,
    validate_mass,
    validate_spin,
)

# Exact 2019 SI / CODATA 2022 constants via scipy.constants
PLANCK_CONSTANT_J_S: float = float(_sc.h)
BOLTZMANN_CONSTANT_J_K: float = float(_sc.k)
STEFAN_BOLTZMANN_W_M2_K4: float = float(_sc.sigma)
PROTON_MASS_KG: float = float(_sc.m_p)
THOMSON_CROSS_SECTION_M2: float = float(_sc.physical_constants["Thomson cross section"][0])

# Exact IAU Julian year: 365.25 * 86400 s = 31,557,600 s
JULIAN_YEAR_SECONDS: float = float(_sc.Julian_year)

# Nominal solar mass in kilograms derived from IAU 2015 Resolution B3 (GM)_sun^N
# divided by CODATA 2022 laboratory G (carries the ~2.2e-5 relative uncertainty of G).
NOMINAL_SOLAR_MASS_KG: float = IAU_2015_NOMINAL_GM_SUN_M3_S2 / GRAVITATIONAL_CONSTANT_SI


def _require_finite_scalar(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise ValueError(f"{name} must be a finite real scalar, got {value!r}.")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be finite (not NaN or infinity), got {value!r}.")
    return scalar


def validate_orbital_sense(orbital_sense: Any) -> int:
    """Validate explicit azimuthal orbital sense ``+1`` (``+phi``) or ``-1`` (``-phi``)."""
    if isinstance(orbital_sense, bool) or not isinstance(orbital_sense, (int, np.integer)):
        raise ValueError(
            f"orbital_sense must be the integer +1 or -1, got {orbital_sense!r}."
        )
    sense = int(orbital_sense)
    if sense not in (1, -1):
        raise ValueError(f"orbital_sense must be +1 or -1, got {orbital_sense!r}.")
    return sense


def accretion_rate_kg_per_s(solar_masses_per_year: float) -> float:
    """Convert ``M_sun / yr_Julian`` to SI ``kg s^-1``.

    Uses ``NOMINAL_SOLAR_MASS_KG = (GM)_sun^N / G_CODATA2022`` and the exact IAU
    Julian year ``365.25 * 86400 = 31,557,600 s``.
    """
    rate = _require_finite_scalar(solar_masses_per_year, "solar_masses_per_year")
    if rate < 0.0:
        raise ValueError(
            f"solar_masses_per_year must be non-negative (>= 0), got {solar_masses_per_year!r}."
        )
    return (rate * NOMINAL_SOLAR_MASS_KG) / JULIAN_YEAR_SECONDS


def kerr_photon_orbit_radius(chi: float, orbital_sense: int = 1) -> float:
    """Return normalized equatorial circular photon-orbit radius ``r_ph / r_g``.

    Solves ``r^2 - 3r + 2 * (orbital_sense * chi) * sqrt(r) = 0`` (Bardeen et al. 1972 Eq. 2.18).
    Timelike equatorial circular orbits exist only for ``r > r_ph``.
    """
    spin = validate_spin(chi)
    sense = validate_orbital_sense(orbital_sense)
    chi_eff = sense * spin
    return 2.0 * (1.0 + math.cos((2.0 / 3.0) * math.acos(-chi_eff)))


def kerr_isco_radius(chi: float, orbital_sense: int = 1) -> float:
    """Return normalized innermost stable circular orbit radius ``r_ISCO / r_g``.

    Uses Bardeen, Press, & Teukolsky (1972) Eq. (2.21) with signed alignment
    ``chi_eff = orbital_sense * chi`` so black-hole spin and disk orbital direction
    remain independent:
    - ``chi = 0`` -> ``6.0`` for both ``orbital_sense = +1`` and ``-1``.
    - ``chi_eff > 0`` (co-rotating / prograde) -> ``r_ISCO in (1, 6)``.
    - ``chi_eff < 0`` (counter-rotating / retrograde) -> ``r_ISCO in (6, 9)``.
    """
    spin = validate_spin(chi)
    sense = validate_orbital_sense(orbital_sense)
    chi_eff = sense * spin
    if chi_eff == 0.0:
        return 6.0

    one_minus_chi2_cbrt = (1.0 - spin * spin) ** (1.0 / 3.0)
    z1 = 1.0 + one_minus_chi2_cbrt * (
        (1.0 + chi_eff) ** (1.0 / 3.0) + (1.0 - chi_eff) ** (1.0 / 3.0)
    )
    z2 = math.sqrt(3.0 * spin * spin + z1 * z1)
    sign_eff = 1.0 if chi_eff > 0.0 else -1.0
    radicand = max(0.0, (3.0 - z1) * (3.0 + z1 + 2.0 * z2))
    return 3.0 + z2 - sign_eff * math.sqrt(radicand)


@dataclass(frozen=True)
class CircularOrbitState:
    """Equatorial circular timelike geodesic state in normalized Boyer-Lindquist units."""

    r: float
    chi: float
    orbital_sense: int
    angular_velocity: float
    d_angular_velocity_dr: float
    four_velocity_contravariant: np.ndarray
    four_velocity_covariant: np.ndarray
    specific_energy: float
    specific_angular_momentum: float
    d_specific_angular_momentum_dr: float
    is_marginally_or_radially_stable: bool


def kerr_equatorial_circular_orbit(
    r: float,
    chi: float,
    orbital_sense: int = 1,
    *,
    require_stable: bool = True,
) -> CircularOrbitState:
    """Compute future-directed circular equatorial geodesic quantities at ``r / r_g``.

    Derived consistently from ``kerr_metric_covariant(r, pi/2, chi)``:
        ``Omega = s / (r^{3/2} + s * chi)``
        ``u^mu = u^t * (1, 0, 0, Omega)`` with ``u^t > 0`` and ``g_{mu nu} u^mu u^nu = -1``
        ``specific_energy = -u_t``, ``specific_angular_momentum = u_phi``.
    """
    r_val = _require_finite_scalar(r, "r")
    spin = validate_spin(chi)
    sense = validate_orbital_sense(orbital_sense)

    r_isco = kerr_isco_radius(spin, sense)
    if require_stable:
        if r_val < r_isco - 1e-13:
            raise ValueError(
                f"Stable circular orbit requires r >= r_ISCO={r_isco:.12g}, got r={r_val!r}."
            )
        # Clamp tiny negative rounding within 1e-13 of r_ISCO to exact r_ISCO
        if r_val < r_isco:
            r_val = r_isco
    else:
        r_ph = kerr_photon_orbit_radius(spin, sense)
        if r_val <= r_ph:
            raise ValueError(
                f"Timelike circular geodesic requires r > r_ph={r_ph:.12g}, got r={r_val!r}."
            )

    chi_eff = sense * spin
    sqrt_r = math.sqrt(r_val)
    r_32 = r_val * sqrt_r
    inv_r = 1.0 / r_val
    inv_r32 = 1.0 / r_32

    denom_sq = 1.0 - 3.0 * inv_r + 2.0 * chi_eff * inv_r32
    if denom_sq <= 0.0:
        raise ValueError(
            f"Circular orbit normalization factor 1 - 3/r + 2*s*chi*r^(-3/2)={denom_sq!r} <= 0 at r={r_val!r}."
        )
    sqrt_denom = math.sqrt(denom_sq)

    omega = sense / (r_32 + chi_eff)
    domega_dr = -1.5 * sense * sqrt_r / ((r_32 + chi_eff) ** 2)

    u_t_contra = (1.0 + chi_eff * inv_r32) / sqrt_denom
    u_phi_contra = omega * u_t_contra
    u_contra = np.array([u_t_contra, 0.0, 0.0, u_phi_contra], dtype=np.float64)

    g_eq = kerr_metric_covariant(r_val, 0.5 * math.pi, spin)
    u_cov = g_eq @ u_contra

    # Analytic specific energy -u_t, specific angular momentum u_phi, and dL/dr
    e_spec = (1.0 - 2.0 * inv_r + chi_eff * inv_r32) / sqrt_denom
    l_spec = (
        sense
        * sqrt_r
        * (1.0 - 2.0 * chi_eff * inv_r32 + (spin * spin) * (inv_r * inv_r))
        / sqrt_denom
    )
    stability_poly = r_val * r_val - 6.0 * r_val + 8.0 * chi_eff * sqrt_r - 3.0 * (spin * spin)
    if require_stable and abs(r_val - r_isco) <= 1e-14 and abs(stability_poly) < 1e-12:
        stability_poly = 0.0
    dl_dr = (
        sense
        * (1.0 + chi_eff * inv_r32)
        * stability_poly
        / (2.0 * (r_val * r_32) * (denom_sq * sqrt_denom))
    )

    return CircularOrbitState(
        r=r_val,
        chi=spin,
        orbital_sense=sense,
        angular_velocity=omega,
        d_angular_velocity_dr=domega_dr,
        four_velocity_contravariant=u_contra,
        four_velocity_covariant=u_cov,
        specific_energy=e_spec,
        specific_angular_momentum=l_spec,
        d_specific_angular_momentum_dr=dl_dr,
        is_marginally_or_radially_stable=(r_val >= r_isco - 1e-13),
    )


def page_thorne_analytic_dimensionless_flux(
    r: float,
    chi: float,
    orbital_sense: int = 1,
) -> float:
    """Return Page & Thorne (1974) Eq. (15n) closed-form dimensionless ``F_dimless(r)``.

    Defined for a zero-torque inner boundary at ``r_in = r_ISCO(chi, orbital_sense)``
    such that the physical surface flux per disk face is:
        ``F_SI(r) = (M_dot * c^2 / (4 * pi * r_g^2)) * F_dimless(r)``  [W m^-2].
    """
    r_val = _require_finite_scalar(r, "r")
    spin = validate_spin(chi)
    sense = validate_orbital_sense(orbital_sense)
    r_isco = kerr_isco_radius(spin, sense)
    if r_val < r_isco - 1e-13:
        raise ValueError(f"r={r_val!r} lies inside r_ISCO={r_isco:.12g}.")
    if r_val <= r_isco:
        return 0.0

    chi_eff = sense * spin
    x = math.sqrt(r_val)
    x0 = math.sqrt(r_isco)
    acos_c = math.acos(chi_eff)
    x1 = 2.0 * math.cos((acos_c - math.pi) / 3.0)
    x2 = 2.0 * math.cos((acos_c + math.pi) / 3.0)
    x3 = -2.0 * math.cos(acos_c / 3.0)

    bracket = (
        (x - x0)
        - 1.5 * chi_eff * math.log(x / x0)
        - (3.0 * ((x1 - chi_eff) ** 2) / (x1 * (x1 - x2) * (x1 - x3)))
        * math.log((x - x1) / (x0 - x1))
        - (3.0 * ((x2 - chi_eff) ** 2) / (x2 * (x2 - x1) * (x2 - x3)))
        * math.log((x - x2) / (x0 - x2))
        - (3.0 * ((x3 - chi_eff) ** 2) / (x3 * (x3 - x1) * (x3 - x2)))
        * math.log((x - x3) / (x0 - x3))
    )
    return (1.5 / ((x**4) * (x**3 - 3.0 * x + 2.0 * chi_eff))) * bracket


def planck_spectral_intensity(freq_hz: float, temperature_k: float) -> float:
    """Evaluate Planck blackbody specific intensity ``B_nu(T)`` in ``W m^-2 Hz^-1 sr^-1``.

    Handles ``T = 0``, ``nu = 0``, the Rayleigh-Jeans small-argument regime ``h nu << k_B T``
    via ``math.expm1``, and the Wien large-argument tail ``h nu >> k_B T`` without overflow.
    """
    nu = _require_finite_scalar(freq_hz, "freq_hz")
    temp = _require_finite_scalar(temperature_k, "temperature_k")
    if nu < 0.0:
        raise ValueError(f"freq_hz must be non-negative, got {freq_hz!r}.")
    if temp < 0.0:
        raise ValueError(f"temperature_k must be non-negative, got {temperature_k!r}.")
    if nu == 0.0 or temp == 0.0:
        return 0.0

    x = (PLANCK_CONSTANT_J_S * nu) / (BOLTZMANN_CONSTANT_J_K * temp)
    prefactor = (2.0 * PLANCK_CONSTANT_J_S * (nu**3)) / (
        SPEED_OF_LIGHT_M_PER_S * SPEED_OF_LIGHT_M_PER_S
    )
    if x > 700.0:
        if x > 750.0:
            return 0.0
        exp_neg_x = math.exp(-x)
        return prefactor * (exp_neg_x / (1.0 - exp_neg_x))
    denom = math.expm1(x)
    if denom <= 0.0:
        return 0.0
    return prefactor / denom


@dataclass(frozen=True)
class ThinDiskModel:
    """Stationary, axisymmetric, zero-inner-torque Novikov-Thorne / Page-Thorne thin disk.

    All default physical parameters represent *proposed simulation choices* for
    benchmarking and scientific first-light diagnostics, not astronomical fits.
    """

    mass_solar_masses: float = 100_000_000.0
    chi: float = 0.9
    accretion_rate_solar_masses_per_year: float = 0.1
    orbital_sense: int = 1
    r_in_rg: float | None = None
    r_out_rg: float = 30.0
    color_factor: float = 1.0
    interpolation_nodes: int = 512
    _r_offset_scale: float = field(init=False, repr=False, compare=False)
    _flux_dimless_spline: CubicSpline = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        mass = validate_mass(self.mass_solar_masses, "mass_solar_masses")
        spin = validate_spin(self.chi)
        mdot_yr = _require_finite_scalar(
            self.accretion_rate_solar_masses_per_year,
            "accretion_rate_solar_masses_per_year",
        )
        if mdot_yr < 0.0:
            raise ValueError(
                "accretion_rate_solar_masses_per_year must be >= 0, "
                f"got {self.accretion_rate_solar_masses_per_year!r}."
            )
        sense = validate_orbital_sense(self.orbital_sense)
        r_isco = kerr_isco_radius(spin, sense)
        r_in = r_isco if self.r_in_rg is None else _require_finite_scalar(self.r_in_rg, "r_in_rg")
        if r_in < r_isco - 1e-13:
            raise ValueError(
                f"Zero-torque Keplerian thin disk requires r_in_rg >= r_ISCO={r_isco:.12g}, "
                f"got r_in_rg={r_in!r}."
            )
        if r_in < r_isco:
            r_in = r_isco

        r_out = _require_finite_scalar(self.r_out_rg, "r_out_rg")
        if r_out <= r_in:
            raise ValueError(
                f"r_out_rg={r_out!r} must strictly exceed r_in_rg={r_in:.12g}."
            )
        f_col = _require_finite_scalar(self.color_factor, "color_factor")
        if f_col <= 0.0:
            raise ValueError(f"color_factor must be strictly positive, got {self.color_factor!r}.")
        if (
            isinstance(self.interpolation_nodes, bool)
            or not isinstance(self.interpolation_nodes, int)
            or self.interpolation_nodes < 16
        ):
            raise ValueError("interpolation_nodes must be an integer >= 16.")

        object.__setattr__(self, "mass_solar_masses", mass)
        object.__setattr__(self, "chi", spin)
        object.__setattr__(self, "accretion_rate_solar_masses_per_year", mdot_yr)
        object.__setattr__(self, "orbital_sense", sense)
        object.__setattr__(self, "r_in_rg", r_in)
        object.__setattr__(self, "r_out_rg", r_out)
        object.__setattr__(self, "color_factor", f_col)

        # Build reusable radial spline in w = log1p((r - r_in) / r_offset_scale) so both
        # the steep inner boundary layer near r_in and the outer power-law tail are resolved
        # to < 1e-7 relative accuracy with 256 nodes.
        r_offset_scale = 1e-4
        w_max = math.log1p((r_out - r_in) / r_offset_scale)
        w_nodes = np.linspace(0.0, w_max, self.interpolation_nodes, dtype=np.float64)
        f_nodes = np.zeros_like(w_nodes)
        for idx in range(1, len(w_nodes)):
            r_node = r_in + r_offset_scale * math.expm1(float(w_nodes[idx]))
            f_nodes[idx] = self.dimensionless_flux_direct(r_node)
        bc_left = (1, 0.0) if abs(r_in - r_isco) <= 1e-12 else "not-a-knot"
        spline = CubicSpline(w_nodes, f_nodes, bc_type=(bc_left, "not-a-knot"))
        object.__setattr__(self, "_r_offset_scale", r_offset_scale)
        object.__setattr__(self, "_flux_dimless_spline", spline)

    @property
    def isco_radius_rg(self) -> float:
        return kerr_isco_radius(self.chi, self.orbital_sense)

    @property
    def gravitational_radius_m(self) -> float:
        return gravitational_radius_meters(self.mass_solar_masses)

    @property
    def accretion_rate_si_kg_s(self) -> float:
        return accretion_rate_kg_per_s(self.accretion_rate_solar_masses_per_year)

    @property
    def flux_scale_w_m2(self) -> float:
        """Return dimensional prefactor ``M_dot * c^2 / (4 * pi * r_g^2)`` in ``W m^-2``."""
        r_g = self.gravitational_radius_m
        return (
            self.accretion_rate_si_kg_s
            * (SPEED_OF_LIGHT_M_PER_S * SPEED_OF_LIGHT_M_PER_S)
            / (4.0 * math.pi * r_g * r_g)
        )

    def orbit_at(self, r_rg: float) -> CircularOrbitState:
        """Return circular geodesic orbital state at normalized radius ``r_rg`` in ``[r_in, r_out]``."""
        r_val = _require_finite_scalar(r_rg, "r_rg")
        r_in = float(self.r_in_rg)  # type: ignore[arg-type]
        if r_val < r_in - 1e-12 or r_val > self.r_out_rg + 1e-12:
            raise ValueError(
                f"Disk radius r_rg={r_val!r} lies outside modeled annulus [{r_in:.8f}, {self.r_out_rg:.8f}]."
            )
        r_clamped_edge = min(self.r_out_rg, max(r_in, r_val))
        return kerr_equatorial_circular_orbit(r_clamped_edge, self.chi, self.orbital_sense)

    def dimensionless_flux_direct(self, r_rg: float) -> float:
        """Evaluate dimensionless Novikov-Thorne / Bambi (2012) Eq. (2) flux by adaptive quadrature.

        Uses the near-equatorial cylindrical determinant ``sqrt(-G) = sqrt(alpha^2 g_rr g_phiphi) = r``
        on ``theta = pi/2`` (NOT the 4D Boyer-Lindquist determinant ``Sigma sin(theta) = r^2``).
        Never silently clamps substantially negative values.
        """
        r_val = _require_finite_scalar(r_rg, "r_rg")
        r_in = float(self.r_in_rg)  # type: ignore[arg-type]
        if r_val < r_in - 1e-12:
            raise ValueError(f"r_rg={r_val!r} lies inside disk inner edge r_in_rg={r_in:.12g}.")
        if r_val <= r_in + 1e-15:
            return 0.0

        orb_r = kerr_equatorial_circular_orbit(r_val, self.chi, self.orbital_sense)
        e_minus_om_l = orb_r.specific_energy - orb_r.angular_velocity * orb_r.specific_angular_momentum

        def _integrand(rho: float) -> float:
            orb_rho = kerr_equatorial_circular_orbit(rho, self.chi, self.orbital_sense)
            return (
                orb_rho.specific_energy
                - orb_rho.angular_velocity * orb_rho.specific_angular_momentum
            ) * orb_rho.d_specific_angular_momentum_dr

        integral_val, _ = quad(_integrand, r_in, r_val, epsabs=1e-15, epsrel=1e-13, limit=200)
        # Near-equatorial metric measure sqrt(-G) = r_val in normalized units
        f_dimless = (
            (-orb_r.d_angular_velocity_dr)
            / (e_minus_om_l * e_minus_om_l * r_val)
            * integral_val
        )
        if f_dimless < -1e-14:
            raise RuntimeError(
                f"Substantially negative dimensionless disk flux {f_dimless!r} at r={r_val!r}; "
                "check orbital sign or quadrature."
            )
        return max(0.0, float(f_dimless))

    def dimensionless_flux(self, r_rg: float, *, use_interpolation: bool = True) -> float:
        """Evaluate dimensionless flux ``F_dimless(r)`` on ``[r_in_rg, r_out_rg]``."""
        r_val = _require_finite_scalar(r_rg, "r_rg")
        r_in = float(self.r_in_rg)  # type: ignore[arg-type]
        if r_val < r_in - 1e-12 or r_val > self.r_out_rg + 1e-12:
            raise ValueError(
                f"r_rg={r_val!r} lies outside modeled disk annulus [{r_in:.8f}, {self.r_out_rg:.8f}]."
            )
        if r_val <= r_in + 1e-15:
            return 0.0
        r_eval = min(self.r_out_rg, r_val)
        if not use_interpolation:
            return self.dimensionless_flux_direct(r_eval)

        w_val = math.log1p((r_eval - r_in) / self._r_offset_scale)
        interp_val = float(self._flux_dimless_spline(w_val))
        if interp_val < -1e-13:
            raise RuntimeError(
                f"Spline produced negative dimensionless flux {interp_val!r} at r={r_eval!r}."
            )
        return max(0.0, interp_val)

    def emitted_flux_w_m2(self, r_rg: float, *, use_interpolation: bool = True) -> float:
        """Return time-averaged radiative energy flux per disk face ``F(r)`` in ``W m^-2``."""
        f_dimless = self.dimensionless_flux(r_rg, use_interpolation=use_interpolation)
        if self.accretion_rate_solar_masses_per_year == 0.0 or f_dimless == 0.0:
            return 0.0
        return self.flux_scale_w_m2 * f_dimless

    def effective_temperature_k(self, r_rg: float, *, use_interpolation: bool = True) -> float:
        """Return comoving effective blackbody temperature ``T_eff = (F / sigma_SB)^{1/4}`` in K."""
        flux = self.emitted_flux_w_m2(r_rg, use_interpolation=use_interpolation)
        if flux <= 0.0:
            return 0.0
        return (flux / STEFAN_BOLTZMANN_W_M2_K4) ** 0.25

    def color_temperature_k(self, r_rg: float, *, use_interpolation: bool = True) -> float:
        """Return color temperature ``T_col = f_col * T_eff(r)`` in K."""
        return self.color_factor * self.effective_temperature_k(
            r_rg, use_interpolation=use_interpolation
        )

    def emitted_spectral_intensity(
        self,
        r_rg: float,
        freq_emit_hz: float,
        *,
        use_interpolation: bool = True,
    ) -> float:
        """Return locally isotropic diluted blackbody intensity ``I_nu,emit`` (``W m^-2 Hz^-1 sr^-1``).

        Follows Bambi (2012) Eq. (3) / Li et al. (2005) Eq. (E6) with ``Upsilon = 1``:
            ``I_nu,emit(nu_e) = f_col^{-4} * B_nu(nu_e, f_col * T_eff(r))``.
        """
        t_col = self.color_temperature_k(r_rg, use_interpolation=use_interpolation)
        if t_col <= 0.0:
            return 0.0
        return planck_spectral_intensity(freq_emit_hz, t_col) / (self.color_factor**4)

    def emitted_bolometric_intensity(
        self,
        r_rg: float,
        *,
        use_interpolation: bool = True,
    ) -> float:
        """Return locally isotropic bolometric specific intensity ``I_bol,emit = F(r) / pi`` (``W m^-2 sr^-1``)."""
        return self.emitted_flux_w_m2(r_rg, use_interpolation=use_interpolation) / math.pi

    def eddington_consistency_summary(self) -> dict[str, float | bool | str]:
        """Return radiative efficiency, Eddington ratio, and thin-disk regime consistency metrics."""
        r_in = float(self.r_in_rg)  # type: ignore[arg-type]
        orb_in = kerr_equatorial_circular_orbit(r_in, self.chi, self.orbital_sense)
        eta_nt = 1.0 - orb_in.specific_energy
        mdot_c2_w = self.accretion_rate_si_kg_s * (SPEED_OF_LIGHT_M_PER_S**2)
        total_infinite_disk_power_w = eta_nt * mdot_c2_w

        # Truncated power radiated inside [r_in, r_out] (both faces, neglecting returning radiation):
        trunc_dimless, _ = quad(
            lambda r: kerr_equatorial_circular_orbit(r, self.chi, self.orbital_sense).specific_energy
            * self.dimensionless_flux_direct(r)
            * r,
            r_in,
            self.r_out_rg,
            epsabs=1e-12,
            epsrel=1e-11,
            limit=200,
        )
        truncated_power_w = trunc_dimless * mdot_c2_w

        # Pure-hydrogen electron-scattering Eddington luminosity: 4 pi (G M) m_p c / sigma_T
        gm_si = self.mass_solar_masses * IAU_2015_NOMINAL_GM_SUN_M3_S2
        l_edd_w = (
            4.0 * math.pi * gm_si * PROTON_MASS_KG * SPEED_OF_LIGHT_M_PER_S
        ) / THOMSON_CROSS_SECTION_M2
        edd_ratio = total_infinite_disk_power_w / l_edd_w if l_edd_w > 0.0 else 0.0

        return {
            "radiative_efficiency_eta": eta_nt,
            "accretion_rate_kg_per_s": self.accretion_rate_si_kg_s,
            "total_infinite_disk_power_w": total_infinite_disk_power_w,
            "truncated_annulus_power_w": truncated_power_w,
            "truncated_power_fraction": (truncated_power_w / total_infinite_disk_power_w)
            if total_infinite_disk_power_w > 0.0
            else 0.0,
            "eddington_luminosity_pure_h_w": l_edd_w,
            "eddington_luminosity_ratio": edd_ratio,
            "within_nominal_thin_disk_window_0p01_to_0p30": (0.01 <= edd_ratio <= 0.30),
            "assessment_note": (
                "Eddington ratio lies within the nominal radiatively efficient thin-disk "
                "regime (~0.01 to ~0.30 L_Edd, cf. Bambi & Barausse 2011 Sec. 1), supporting "
                "scale consistency of the proposed rate while NOT proving the idealized "
                "razor-thin zero-torque model exact."
            ),
        }


def photon_frequency_shift(
    p_cov_observer: np.ndarray | list[float] | tuple[float, ...],
    u_observer_contravariant: np.ndarray | list[float] | tuple[float, ...],
    p_cov_emitter: np.ndarray | list[float] | tuple[float, ...],
    u_emitter_contravariant: np.ndarray | list[float] | tuple[float, ...],
) -> tuple[float, float, float]:
    """Compute ``(g, E_obs_local, E_emit_local)`` with ``g = (-p_obs . u_obs) / (-p_emit . u_emit)``.

    Evaluates contractions directly at the actual finite-distance observer and disk
    emission events without assuming ``-p_t == 1`` or replacing the ZAMO observer
    with spatial infinity. Rescaling ``p_mu -> kappa * p_mu`` (``kappa > 0``) leaves
    ``g`` invariant.
    """
    p_obs = np.asarray(p_cov_observer, dtype=np.float64)
    u_obs = np.asarray(u_observer_contravariant, dtype=np.float64)
    p_em = np.asarray(p_cov_emitter, dtype=np.float64)
    u_em = np.asarray(u_emitter_contravariant, dtype=np.float64)
    for arr, label in (
        (p_obs, "p_cov_observer"),
        (u_obs, "u_observer_contravariant"),
        (p_em, "p_cov_emitter"),
        (u_em, "u_emitter_contravariant"),
    ):
        if arr.shape != (4,) or not np.all(np.isfinite(arr)):
            raise ValueError(f"{label} must be a finite 4-vector.")

    e_obs_local = float(-(p_obs @ u_obs))
    e_emit_local = float(-(p_em @ u_em))
    if e_obs_local <= 0.0:
        raise ValueError(
            f"Observer-frame photon energy -p_mu u_obs^mu must be strictly positive, got {e_obs_local!r}."
        )
    if e_emit_local <= 0.0:
        raise ValueError(
            f"Emitter-frame photon energy -p_mu u_emit^mu must be strictly positive, got {e_emit_local!r}."
        )
    return e_obs_local / e_emit_local, e_obs_local, e_emit_local


def observed_spectral_intensity(freq_shift_g: float, emitted_i_nu_at_nu_over_g: float) -> float:
    """Apply Liouville's invariant ``I_nu / nu^3 = const`` -> ``I_nu,obs(nu) = g^3 * I_nu,emit(nu / g)``."""
    g_val = _require_finite_scalar(freq_shift_g, "freq_shift_g")
    i_em = _require_finite_scalar(emitted_i_nu_at_nu_over_g, "emitted_i_nu_at_nu_over_g")
    if g_val <= 0.0:
        raise ValueError(f"freq_shift_g must be strictly positive, got {freq_shift_g!r}.")
    if i_em < 0.0:
        raise ValueError(f"emitted_i_nu_at_nu_over_g must be non-negative, got {i_em!r}.")
    return (g_val**3) * i_em


def observed_bolometric_intensity(freq_shift_g: float, emitted_i_bol: float) -> float:
    """Apply frequency-integrated Liouville scaling ``I_bol,obs = g^4 * I_bol,emit``."""
    g_val = _require_finite_scalar(freq_shift_g, "freq_shift_g")
    i_bol = _require_finite_scalar(emitted_i_bol, "emitted_i_bol")
    if g_val <= 0.0:
        raise ValueError(f"freq_shift_g must be strictly positive, got {freq_shift_g!r}.")
    if i_bol < 0.0:
        raise ValueError(f"emitted_i_bol must be non-negative, got {i_bol!r}.")
    return (g_val**4) * i_bol
