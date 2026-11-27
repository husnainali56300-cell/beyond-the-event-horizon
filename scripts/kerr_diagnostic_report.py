"""Generate a privacy-safe numerical diagnostic report for the Kerr geometry module.

Loads the proposed configuration (``config/simulation_proposed.json``), computes
physical length/time scales, horizon and stationary-limit radii, a sample metric
evaluation, and numerical consistency residuals, writing JSON output into the
Git-ignored ``output/`` directory without recording local paths or machine details.
"""

from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import sys

import numpy as np
import scipy.linalg as sla

from beyond_the_event_horizon import (
    GRAVITATIONAL_CONSTANT_SI,
    GRAVITATIONAL_CONSTANT_SI_UNCERTAINTY,
    IAU_2015_NOMINAL_GM_SUN_M3_S2,
    SPEED_OF_LIGHT_M_PER_S,
    gravitational_radius_meters,
    gravitational_time_seconds,
    kerr_delta,
    kerr_metric_covariant,
    kerr_metric_inverse,
    kerr_sigma,
    load_simulation_config,
    outer_horizon_radius,
    outer_stationary_limit_radius,
    spin_length_meters,
)


def _reference_fixture_residual() -> float:
    """Return max absolute error on the independent r=5, theta=pi/2, chi=0.5 rational fixture."""
    expected = np.zeros((4, 4), dtype=np.float64)
    expected[0, 0] = float(Fraction(-3, 5))
    expected[0, 3] = expected[3, 0] = float(Fraction(-1, 5))
    expected[1, 1] = float(Fraction(100, 61))
    expected[2, 2] = 25.0
    expected[3, 3] = float(Fraction(507, 20))
    actual = kerr_metric_covariant(5.0, math.pi / 2.0, 0.5)
    return float(np.max(np.abs(actual - expected)))


def build_diagnostic_report() -> dict[str, object]:
    cfg = load_simulation_config()
    mass_msun = cfg.mass_solar_masses
    chi = cfg.dimensionless_spin
    theta_deg = cfg.inclination_deg_from_spin_axis
    theta_rad = math.radians(theta_deg)

    r_g_m = gravitational_radius_meters(mass_msun)
    t_g_s = gravitational_time_seconds(mass_msun)
    a_si_m = spin_length_meters(mass_msun, chi)

    r_plus_norm = outer_horizon_radius(chi)
    r_ergo_inc_norm = outer_stationary_limit_radius(theta_rad, chi)
    r_ergo_eq_norm = outer_stationary_limit_radius(math.pi / 2.0, chi)

    # Sample evaluation at normalized r = 6.0 and configured inclination theta = 60 deg
    sample_r = 6.0
    g_sample = kerr_metric_covariant(sample_r, theta_rad, chi)
    g_inv_sample = kerr_metric_inverse(sample_r, theta_rad, chi)
    eye4 = np.eye(4, dtype=np.float64)

    sample_sigma = kerr_sigma(sample_r, theta_rad, chi)
    sample_delta = kerr_delta(sample_r, chi)
    expected_det = -(sample_sigma * sample_sigma) * (math.sin(theta_rad) ** 2)
    actual_det = float(sla.det(g_sample))
    lu_inv_sample = sla.inv(g_sample)
    eigs_sample = np.linalg.eigvalsh(g_sample)

    # Grid-wide worst-case residuals across representative well-conditioned exterior points
    max_grid_id_res = 0.0
    max_grid_lu_rel = 0.0
    max_grid_det_rel = 0.0
    for grid_chi in (-0.9, -0.5, 0.0, 0.5, 0.9):
        rp = outer_horizon_radius(grid_chi)
        for dr in (0.25, 1.0, 4.0, 15.0):
            rr = rp + dr
            for th in (0.25, math.pi / 6.0, math.pi / 3.0, math.pi / 2.0, 2.5):
                gg = kerr_metric_covariant(rr, th, grid_chi)
                gi = kerr_metric_inverse(rr, th, grid_chi)
                lu = sla.inv(gg)
                sig = kerr_sigma(rr, th, grid_chi)
                det_exp = -(sig * sig) * (math.sin(th) ** 2)
                det_act = float(sla.det(gg))

                max_grid_id_res = max(max_grid_id_res, float(np.max(np.abs(gg @ gi - eye4))))
                max_grid_lu_rel = max(
                    max_grid_lu_rel,
                    float(np.max(np.abs(gi - lu)) / np.max(np.abs(lu))),
                )
                max_grid_det_rel = max(
                    max_grid_det_rel,
                    abs(det_act - det_exp) / abs(det_exp),
                )

    return {
        "report_type": "kerr_geometry_numerical_diagnostic",
        "disclaimer": (
            "Numerical geometry diagnostic for proposed simulation parameters only. "
            "Not an observational black-hole measurement and not a rendered image."
        ),
        "configured_parameters": {
            "parameter_status": cfg.parameter_status,
            "model": cfg.model,
            "mass_solar_masses": mass_msun,
            "dimensionless_spin_chi": chi,
            "observer_inclination_deg": theta_deg,
            "observer_inclination_rad": theta_rad,
        },
        "constants_provenance": {
            "speed_of_light_m_s": {
                "value": SPEED_OF_LIGHT_M_PER_S,
                "status": "exact_SI_2019",
            },
            "iau_2015_nominal_gm_sun_m3_s2": {
                "value": IAU_2015_NOMINAL_GM_SUN_M3_S2,
                "status": "adopted_nominal_convention_IAU_2015_Resolution_B3",
            },
            "codata_2022_G_m3_kg_s2": {
                "value": GRAVITATIONAL_CONSTANT_SI,
                "standard_uncertainty": GRAVITATIONAL_CONSTANT_SI_UNCERTAINTY,
                "status": "empirical_CODATA_2022",
            },
        },
        "physical_scales": {
            "gravitational_radius_m": r_g_m,
            "gravitational_radius_km": r_g_m / 1000.0,
            "gravitational_time_s": t_g_s,
            "spin_length_a_m": a_si_m,
            "spin_length_a_km": a_si_m / 1000.0,
        },
        "characteristic_coordinate_radii": {
            "outer_horizon_r_plus_over_rg": r_plus_norm,
            "outer_horizon_r_plus_m": r_plus_norm * r_g_m,
            "outer_horizon_r_plus_km": (r_plus_norm * r_g_m) / 1000.0,
            "outer_stationary_limit_at_inclination_over_rg": r_ergo_inc_norm,
            "outer_stationary_limit_at_inclination_km": (r_ergo_inc_norm * r_g_m) / 1000.0,
            "outer_stationary_limit_equatorial_over_rg": r_ergo_eq_norm,
            "outer_stationary_limit_equatorial_km": (r_ergo_eq_norm * r_g_m) / 1000.0,
        },
        "sample_metric_evaluation": {
            "coordinates_boyer_lindquist_normalized": {
                "t": 0.0,
                "r": sample_r,
                "theta_rad": theta_rad,
                "theta_deg": theta_deg,
                "phi_rad": 0.0,
                "chi": chi,
            },
            "sigma": sample_sigma,
            "delta": sample_delta,
            "covariant_g_mu_nu": g_sample.tolist(),
            "contravariant_g_mu_nu": g_inv_sample.tolist(),
            "eigenvalues_g_mu_nu": eigs_sample.tolist(),
        },
        "numerical_consistency_diagnostics": {
            "sample_symmetry_residual_max_abs": float(np.max(np.abs(g_sample - g_sample.T))),
            "sample_identity_residual_max_abs": float(np.max(np.abs(g_sample @ g_inv_sample - eye4))),
            "sample_analytic_vs_lu_inverse_rel_err": float(
                np.max(np.abs(g_inv_sample - lu_inv_sample)) / np.max(np.abs(lu_inv_sample))
            ),
            "sample_determinant_rel_err": abs(actual_det - expected_det) / abs(expected_det),
            "equatorial_r5_chi0p5_reference_fixture_max_abs_err": _reference_fixture_residual(),
            "exterior_grid_max_identity_residual_abs": max_grid_id_res,
            "exterior_grid_max_analytic_vs_lu_inverse_rel_err": max_grid_lu_rel,
            "exterior_grid_max_determinant_rel_err": max_grid_det_rel,
        },
    }


def main() -> int:
    report = build_diagnostic_report()
    repo_root = Path(__file__).resolve().parents[1]
    out_dir = repo_root / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "kerr_diagnostic_report.json"
    out_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))
    print("\nSaved diagnostic report to: output/kerr_diagnostic_report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
