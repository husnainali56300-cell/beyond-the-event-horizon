"""Independent physical and numerical tests for Kerr circular orbits and thin-disk emission."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad

from beyond_the_event_horizon.disk import (
    BOLTZMANN_CONSTANT_J_K,
    JULIAN_YEAR_SECONDS,
    NOMINAL_SOLAR_MASS_KG,
    PLANCK_CONSTANT_J_S,
    STEFAN_BOLTZMANN_W_M2_K4,
    ThinDiskModel,
    accretion_rate_kg_per_s,
    kerr_equatorial_circular_orbit,
    kerr_isco_radius,
    page_thorne_analytic_dimensionless_flux,
    planck_spectral_intensity,
)
from beyond_the_event_horizon.kerr import (
    IAU_2015_NOMINAL_GM_SUN_M3_S2,
    SPEED_OF_LIGHT_M_PER_S,
    kerr_metric_covariant,
)


# ---------------------------------------------------------------------------
# Section 5: Circular Equatorial Geodesics, ISCO, and Signed-Spin / Sense
# ---------------------------------------------------------------------------
def test_isco_schwarzschild_and_kerr_prograde_retrograde_references() -> None:
    # Exact Schwarzschild ISCO = 6 r_g for both +phi and -phi orbital senses
    assert kerr_isco_radius(0.0, 1) == pytest.approx(6.0, rel=0.0, abs=1e-15)
    assert kerr_isco_radius(0.0, -1) == pytest.approx(6.0, rel=0.0, abs=1e-15)

    # Bambi (2012, arXiv:1210.5679v2) Table 2 prograde Kerr ISCO benchmarks:
    assert kerr_isco_radius(0.5, 1) == pytest.approx(4.2330025, rel=1e-6)
    assert kerr_isco_radius(0.9, 1) == pytest.approx(2.3208830, rel=1e-6)
    assert kerr_isco_radius(0.999, 1) == pytest.approx(1.1817646, rel=1e-6)

    # Retrograde vs prograde ordering & exact root of r^2 - 6r + 8*(s*chi)*sqrt(r) - 3*chi^2 = 0
    for chi in (-0.9, -0.5, 0.5, 0.9):
        for s in (1, -1):
            r_isco = kerr_isco_radius(chi, s)
            chi_eff = s * chi
            poly = r_isco**2 - 6.0 * r_isco + 8.0 * chi_eff * math.sqrt(r_isco) - 3.0 * chi**2
            assert abs(poly) < 1e-12
            if chi_eff > 0:
                assert 1.0 < r_isco < 6.0
            else:
                assert 6.0 < r_isco < 9.0

    # Changing spin chi without changing orbital_sense does NOT silently flip disk direction:
    # +phi disk around chi=-0.9 is retrograde (r_ISCO ~ 8.71735), matching -phi disk around +0.9!
    assert kerr_isco_radius(-0.9, 1) == pytest.approx(kerr_isco_radius(0.9, -1), rel=1e-14)
    assert kerr_isco_radius(-0.9, -1) == pytest.approx(kerr_isco_radius(0.9, 1), rel=1e-14)


@pytest.mark.parametrize("chi", [-0.9, -0.4, 0.0, 0.5, 0.9])
@pytest.mark.parametrize("orbital_sense", [1, -1])
def test_circular_orbit_normalization_and_independent_metric_geodesic_condition(
    chi: float,
    orbital_sense: int,
) -> None:
    r_isco = kerr_isco_radius(chi, orbital_sense)
    for dr in (0.0, 0.35, 3.0, 20.0):
        r = r_isco + dr
        orb = kerr_equatorial_circular_orbit(r, chi, orbital_sense)

        # Future-directed timelike normalization g_{mu nu} u^mu u^nu = -1
        g = kerr_metric_covariant(r, 0.5 * math.pi, chi)
        u = orb.four_velocity_contravariant
        assert u[0] > 0.0
        assert (u[3] > 0.0) if orbital_sense == 1 else (u[3] < 0.0)
        assert float(u @ g @ u) == pytest.approx(-1.0, rel=1e-14, abs=1e-14)

        # Independent radial geodesic equilibrium: (1/2) (d_r g_{alpha beta}) u^alpha u^beta = 0
        # 1) Exact complex-step derivative of equatorial covariant metric entries:
        rc = complex(r, 1e-30)
        g_tt_dr = float(np.imag(-(1.0 - 2.0 / rc))) / 1e-30
        g_tph_dr = float(np.imag(-(2.0 * chi / rc))) / 1e-30
        g_phph_dr = float(np.imag(rc * rc + chi * chi + (2.0 * chi * chi) / rc)) / 1e-30
        accel_cs = 0.5 * (
            g_tt_dr * (u[0] ** 2) + 2.0 * g_tph_dr * u[0] * u[3] + g_phph_dr * (u[3] ** 2)
        )
        assert abs(accel_cs) < 1e-14

        # 2) Central finite difference on kerr_metric_covariant directly:
        h = 1e-5
        dg_dr = (
            kerr_metric_covariant(r + h, 0.5 * math.pi, chi)
            - kerr_metric_covariant(r - h, 0.5 * math.pi, chi)
        ) / (2.0 * h)
        radial_accel = 0.5 * float(u @ dg_dr @ u)
        assert abs(radial_accel) < 5e-10

        # Specific energy & angular momentum match metric contractions -u_t and +u_phi
        u_cov = g @ u
        assert orb.specific_energy == pytest.approx(-float(u_cov[0]), rel=1e-14, abs=1e-14)
        assert orb.specific_angular_momentum == pytest.approx(float(u_cov[3]), rel=1e-14, abs=1e-14)

        # Supported domain guard: radii strictly inside ISCO are rejected when require_stable=True
        with pytest.raises(ValueError, match="r_ISCO"):
            kerr_equatorial_circular_orbit(r_isco - 0.05, chi, orbital_sense, require_stable=True)


# ---------------------------------------------------------------------------
# Section 7: Novikov-Thorne / Page-Thorne Surface Flux, Temperature, & Planck
# ---------------------------------------------------------------------------
def test_thin_disk_flux_boundary_scaling_newtonian_limit_and_page_thorne_identity() -> None:
    disk_01 = ThinDiskModel(
        mass_solar_masses=1e8,
        chi=0.9,
        accretion_rate_solar_masses_per_year=0.1,
        orbital_sense=1,
        r_out_rg=600.0,
        color_factor=1.0,
    )
    disk_04 = ThinDiskModel(
        mass_solar_masses=1e8,
        chi=0.9,
        accretion_rate_solar_masses_per_year=0.4,
        orbital_sense=1,
        r_out_rg=600.0,
        color_factor=1.0,
    )
    r_in = float(disk_01.r_in_rg)  # type: ignore[arg-type]

    # 1. Exact zero flux & temperature at the zero-torque inner boundary
    assert disk_01.emitted_flux_w_m2(r_in, use_interpolation=False) == 0.0
    assert disk_01.emitted_flux_w_m2(r_in, use_interpolation=True) == 0.0
    assert disk_01.effective_temperature_k(r_in) == 0.0

    # 2. Strictly positive exterior flux, linear Mdot scaling, and Mdot^(1/4) temperature scaling
    test_radii = [r_in + 1e-3, r_in + 0.05, 3.5, 10.0, 30.0, 500.0]
    for r_val in test_radii:
        f1_dir = disk_01.emitted_flux_w_m2(r_val, use_interpolation=False)
        f4_dir = disk_04.emitted_flux_w_m2(r_val, use_interpolation=False)
        assert f1_dir > 0.0
        assert f4_dir == pytest.approx(4.0 * f1_dir, rel=1e-14)
        assert disk_04.effective_temperature_k(r_val, use_interpolation=False) == pytest.approx(
            (4.0**0.25) * disk_01.effective_temperature_k(r_val, use_interpolation=False),
            rel=1e-14,
        )

        # Independent closed-form Page & Thorne (1974) Eq. (15n) cross-check
        # (Near r_in, the closed-form sum of logs cancels O(1) terms down to O((r - r_in)^(3/2)))
        f_pt = disk_01.flux_scale_w_m2 * page_thorne_analytic_dimensionless_flux(r_val, 0.9, 1)
        rel_tol = 1e-8 if r_val < r_in + 2e-3 else (1e-11 if r_val < r_in + 0.2 else 1e-13)
        assert f1_dir == pytest.approx(f_pt, rel=rel_tol)

    # 3. Spline interpolation accuracy vs direct quadrature (including near inner & outer edges)
    disk_30 = ThinDiskModel(r_out_rg=30.0)
    for r_val in [r_in + 1e-3, r_in + 0.02, r_in + 0.2, 3.44, 8.0, 29.9]:
        f_interp = disk_30.emitted_flux_w_m2(r_val, use_interpolation=True)
        f_direct = disk_30.emitted_flux_w_m2(r_val, use_interpolation=False)
        assert f_interp == pytest.approx(f_direct, rel=2e-4 if r_val < r_in + 5e-3 else 1e-6)

    # 4. Large-radius asymptotic convergence to leading Newtonian limit 3 G M Mdot / (8 pi r_phys^3)
    #    (Page & Thorne Eq. 15n approaches the r^-3 law with O(ln(r) / sqrt(r)) subleading decay)
    gm_si = 1e8 * IAU_2015_NOMINAL_GM_SUN_M3_S2
    mdot_si = accretion_rate_kg_per_s(0.1)
    disk_asympt = ThinDiskModel(
        mass_solar_masses=1e8,
        chi=0.9,
        accretion_rate_solar_masses_per_year=0.1,
        orbital_sense=1,
        r_out_rg=60_000.0,
        interpolation_nodes=64,
    )
    rel_devs: list[float] = []
    for r_far in (600.0, 5_000.0, 50_000.0):
        r_phys = r_far * disk_asympt.gravitational_radius_m
        f_newtonian_leading = (3.0 * gm_si * mdot_si) / (8.0 * math.pi * (r_phys**3))
        f_rel_far = disk_asympt.emitted_flux_w_m2(r_far, use_interpolation=False)
        rel_devs.append(abs(f_rel_far - f_newtonian_leading) / f_newtonian_leading)
    assert rel_devs[2] < rel_devs[1] < rel_devs[0]
    assert rel_devs[2] < 0.02

    # 5. Global radiative efficiency check: 4 pi r_g^2 int_{r_in}^inf E_disk(r) F(r) r dr = (1 - E_ISCO) Mdot c^2
    orb_isco = kerr_equatorial_circular_orbit(r_in, 0.9, 1)
    expected_efficiency = 1.0 - orb_isco.specific_energy
    integrated_eff, _ = quad(
        lambda r: kerr_equatorial_circular_orbit(r, 0.9, 1).specific_energy
        * page_thorne_analytic_dimensionless_flux(r, 0.9, 1)
        * r,
        r_in,
        np.inf,
        epsabs=1e-11,
        epsrel=1e-10,
        limit=300,
    )
    assert integrated_eff == pytest.approx(expected_efficiency, rel=1e-9)


def test_planck_stability_and_bolometric_integral_identity() -> None:
    # Zero temperature & zero frequency stability
    assert planck_spectral_intensity(0.0, 50_000.0) == 0.0
    assert planck_spectral_intensity(1e15, 0.0) == 0.0

    # Rayleigh-Jeans small-argument regime: B_nu -> 2 nu^2 k_B T / c^2
    t_k = 100_000.0
    nu_low = 1e6  # x = h nu / (k_B T) ~ 4.8e-10
    rj_expected = (2.0 * (nu_low**2) * BOLTZMANN_CONSTANT_J_K * t_k) / (SPEED_OF_LIGHT_M_PER_S**2)
    assert planck_spectral_intensity(nu_low, t_k) == pytest.approx(rj_expected, rel=1e-8)

    # Wien extreme large-argument regime: no overflow or NaN
    val_wien = planck_spectral_intensity(1e19, 1000.0)  # x ~ 480,000 >> 709
    assert val_wien == 0.0 and math.isfinite(val_wien)

    # Frequency integral of emitted diluted blackbody equals F(r) / pi for both f_col=1 and f_col=1.7
    for f_col in (1.0, 1.7):
        disk = ThinDiskModel(color_factor=f_col)
        r_sample = 4.0
        i_bol = disk.emitted_bolometric_intensity(r_sample, use_interpolation=False)
        t_col = disk.color_temperature_k(r_sample, use_interpolation=False)
        nu_scale = (BOLTZMANN_CONSTANT_J_K * t_col) / PLANCK_CONSTANT_J_S

        # Integrate in u = nu / nu_scale over [0, inf)
        integral_i_nu, _ = quad(
            lambda u: disk.emitted_spectral_intensity(
                r_sample, u * nu_scale, use_interpolation=False
            )
            * nu_scale,
            0.0,
            200.0,
            epsabs=1e-12,
            epsrel=1e-11,
        )
        assert integral_i_nu == pytest.approx(i_bol, rel=1e-10)

    # Unit-conversion provenance check
    assert JULIAN_YEAR_SECONDS == 31_557_600.0
    assert accretion_rate_kg_per_s(1.0) == pytest.approx(
        NOMINAL_SOLAR_MASS_KG / 31_557_600.0, rel=1e-15
    )
    edd = ThinDiskModel().eddington_consistency_summary()
    assert edd["within_nominal_thin_disk_window_0p01_to_0p30"] is True
