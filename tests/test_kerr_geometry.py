"""Scientific and numerical verification tests for the exterior Kerr geometry foundation.

Scope note:
Passing these tests verifies unit conversions, horizon and stationary-limit surface
formulas, and algebraic/numerical properties of the covariant and contravariant
Boyer-Lindquist Kerr metric on the supported exterior non-extremal domain.
It does NOT validate photon trajectories, apparent shadow outlines, radiative
transfer, accretion-disk physics, or rendered images.

Numerical tolerances & justification (IEEE-754 binary64):
- Floating-point spacing definitions: ``np.finfo(np.float64).eps = 2^-52 ~ 2.22e-16``
  (spacing between 1.0 and the next larger float64), whereas the round-to-nearest
  unit roundoff is ``u = 2^-53 ~ 1.11e-16`` (equal to ``np.finfo(np.float64).epsneg``).
- ``RTOL_EXACT = 1e-14``, ``ATOL_EXACT = 1e-14``: For closed-form scalar and exact
  rational matrix fixtures at well-conditioned points (r in [3, 10], theta bounded
  away from {0, pi}), allowing ~45 ``eps`` (~90 unit roundoffs ``u``) for standard-library
  transcendental evaluations (sin, cos, sqrt) and small rational combinations.
- ``ATOL_INV_GRID = 1e-13``, ``RTOL_INV_LU = 1e-13``: For 4x4 matrix-inverse
  consistency ``||g @ g_inv - I||_max`` and cross-checks against ``scipy.linalg.inv``
  over the well-conditioned exterior test grid where cond_2(g) <= 10^3.
- ``RTOL_DET_GRID = 1e-13``, ``ATOL_DET_GRID = 1e-13``: For comparing LU determinant
  ``scipy.linalg.det(g)`` against ``-Sigma^2 sin^2(theta)`` across entries scaling
  up to O(r^4).
- Near-boundary tests (Section K) explicitly scale inverse-residual bounds by the
  measured 2-norm condition number ``cond_2(g) * eps`` because conditioning degrades
  as ``Delta -> 0+`` (horizon) or ``sin(theta) -> 0+`` (polar axis).
"""

from __future__ import annotations

from decimal import Decimal, getcontext
from fractions import Fraction
import math
from typing import Any

import numpy as np
import pytest
import scipy.constants as sc
import scipy.linalg as sla

from beyond_the_event_horizon.kerr import (
    GRAVITATIONAL_CONSTANT_SI,
    GRAVITATIONAL_CONSTANT_SI_UNCERTAINTY,
    IAU_2015_NOMINAL_GM_SUN_M3_S2,
    SPEED_OF_LIGHT_M_PER_S,
    gravitational_radius_from_kg,
    gravitational_radius_meters,
    gravitational_time_from_kg,
    gravitational_time_seconds,
    kerr_delta,
    kerr_metric_covariant,
    kerr_metric_inverse,
    kerr_sigma,
    outer_horizon_radius,
    outer_stationary_limit_radius,
    spin_length_meters,
)

RTOL_EXACT = 1e-14
ATOL_EXACT = 1e-14
ATOL_INV_GRID = 1e-13
RTOL_INV_LU = 1e-13
RTOL_DET_GRID = 1e-13
ATOL_DET_GRID = 1e-13


def test_unit_conversion_scales_and_constants_provenance() -> None:
    assert SPEED_OF_LIGHT_M_PER_S == 299_792_458.0
    assert GRAVITATIONAL_CONSTANT_SI == pytest.approx(float(sc.G), rel=0.0, abs=0.0)
    assert GRAVITATIONAL_CONSTANT_SI_UNCERTAINTY > 0.0

    # Proposed M = 10^8 nominal solar masses: independently compute using Decimal.
    getcontext().prec = 50
    gm_dec = Decimal("1e8") * Decimal("1.3271244e20")
    c_dec = Decimal("299792458")
    rg_expected = float(gm_dec / (c_dec * c_dec))
    tg_expected = float(gm_dec / (c_dec * c_dec * c_dec))

    rg = gravitational_radius_meters(100_000_000.0)
    tg = gravitational_time_seconds(100_000_000.0)
    assert rg == pytest.approx(rg_expected, rel=RTOL_EXACT, abs=ATOL_EXACT)
    assert tg == pytest.approx(tg_expected, rel=RTOL_EXACT, abs=ATOL_EXACT)
    assert rg / SPEED_OF_LIGHT_M_PER_S == pytest.approx(tg, rel=RTOL_EXACT, abs=ATOL_EXACT)

    # Signed dimensional spin length a = chi * r_g
    assert spin_length_meters(100_000_000.0, 0.9) == pytest.approx(0.9 * rg, rel=RTOL_EXACT)
    assert spin_length_meters(100_000_000.0, -0.9) == pytest.approx(-0.9 * rg, rel=RTOL_EXACT)

    # SI-kilogram helpers use CODATA 2022 G consistently with nominal solar mass M_sun = GM_sun / G
    derived_m_sun_kg = IAU_2015_NOMINAL_GM_SUN_M3_S2 / GRAVITATIONAL_CONSTANT_SI
    assert gravitational_radius_from_kg(derived_m_sun_kg) == pytest.approx(
        gravitational_radius_meters(1.0),
        rel=RTOL_EXACT,
    )
    assert gravitational_time_from_kg(derived_m_sun_kg) == pytest.approx(
        gravitational_time_seconds(1.0),
        rel=RTOL_EXACT,
    )


# ---------------------------------------------------------------------------
# A. Schwarzschild limit (chi = 0)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("r", [2.5, 3.0, 6.0, 25.0])
@pytest.mark.parametrize("theta", [0.25, math.pi / 6.0, math.pi / 2.0, 2.4])
def test_schwarzschild_limit_at_zero_spin(r: float, theta: float) -> None:
    f = 1.0 - 2.0 / r
    sin2 = math.sin(theta) ** 2
    expected_cov = np.diag([-f, 1.0 / f, r * r, r * r * sin2])
    expected_inv = np.diag([-1.0 / f, f, 1.0 / (r * r), 1.0 / (r * r * sin2)])

    g_cov = kerr_metric_covariant(r, theta, 0.0)
    g_inv = kerr_metric_inverse(r, theta, 0.0)

    np.testing.assert_allclose(g_cov, expected_cov, rtol=RTOL_EXACT, atol=ATOL_EXACT)
    np.testing.assert_allclose(g_inv, expected_inv, rtol=RTOL_EXACT, atol=ATOL_EXACT)


# ---------------------------------------------------------------------------
# B. Horizon checks (zero spin, Pythagorean rational spins, and proposed chi=0.9)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("chi_frac", "expected_r_plus_frac"),
    [
        (Fraction(0, 1), Fraction(2, 1)),
        (Fraction(3, 5), Fraction(9, 5)),
        (Fraction(-3, 5), Fraction(9, 5)),
        (Fraction(4, 5), Fraction(8, 5)),
        (Fraction(-4, 5), Fraction(8, 5)),
        (Fraction(5, 13), Fraction(25, 13)),
        (Fraction(-12, 13), Fraction(18, 13)),
    ],
)
def test_outer_horizon_analytic_pythagorean_values(
    chi_frac: Fraction,
    expected_r_plus_frac: Fraction,
) -> None:
    chi = float(chi_frac)
    expected = float(expected_r_plus_frac)
    r_plus = outer_horizon_radius(chi)
    assert r_plus == pytest.approx(expected, rel=RTOL_EXACT, abs=ATOL_EXACT)
    assert kerr_delta(r_plus, chi) == pytest.approx(0.0, abs=ATOL_EXACT)


def test_outer_horizon_for_proposed_spin_0_point_9() -> None:
    # Independent 50-digit Decimal calculation: 1 + sqrt(1 - 0.81) = 1 + sqrt(19)/10
    getcontext().prec = 50
    expected_dec = Decimal("1") + (Decimal("19").sqrt() / Decimal("10"))
    expected = float(expected_dec)

    actual_pos = outer_horizon_radius(0.9)
    actual_neg = outer_horizon_radius(-0.9)
    assert actual_pos == pytest.approx(expected, rel=RTOL_EXACT, abs=ATOL_EXACT)
    assert actual_neg == pytest.approx(expected, rel=RTOL_EXACT, abs=ATOL_EXACT)
    assert abs(actual_pos - expected) <= 1e-15


# ---------------------------------------------------------------------------
# C. Stationary-limit surface checks (equatorial, polar, and off-axis)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("chi", [-0.95, -0.6, 0.0, 0.6, 0.9, 0.99])
def test_stationary_limit_equatorial_and_polar_limits(chi: float) -> None:
    r_plus = outer_horizon_radius(chi)

    # Equatorial limit: cos(pi/2) = 0 => r_E^+ = 2 for all spins
    r_eq = outer_stationary_limit_radius(math.pi / 2.0, chi)
    assert r_eq == pytest.approx(2.0, rel=RTOL_EXACT, abs=ATOL_EXACT)

    # Polar limits (theta = 0 and theta = pi): valid on axis and coincide with r_+
    r_north = outer_stationary_limit_radius(0.0, chi)
    r_south = outer_stationary_limit_radius(math.pi, chi)
    assert r_north == pytest.approx(r_plus, rel=RTOL_EXACT, abs=ATOL_EXACT)
    assert r_south == pytest.approx(r_plus, rel=RTOL_EXACT, abs=ATOL_EXACT)

    if chi != 0.0:
        assert r_eq > r_plus
        r_mid = outer_stationary_limit_radius(math.pi / 3.0, chi)
        assert r_plus < r_mid < r_eq
        # At r = r_E^+(theta), g_tt vanishes by definition while r > r_+ is exterior
        g_on_ergo = kerr_metric_covariant(r_mid, math.pi / 3.0, chi)
        assert g_on_ergo[0, 0] == pytest.approx(0.0, abs=ATOL_EXACT)


def test_stationary_limit_independent_off_axis_fixture() -> None:
    # At chi = 4/5, theta = pi/3 (cos^2 theta = 1/4): 1 + sqrt(1 - 16/100) = 1 + sqrt(21)/5
    getcontext().prec = 50
    expected = float(Decimal("1") + Decimal("21").sqrt() / Decimal("5"))
    assert outer_stationary_limit_radius(math.pi / 3.0, 0.8) == pytest.approx(
        expected,
        rel=RTOL_EXACT,
        abs=ATOL_EXACT,
    )


# ---------------------------------------------------------------------------
# D. Metric symmetry, stationarity/axisymmetry, and inverse consistency
# ---------------------------------------------------------------------------
def test_metric_symmetry_and_inverse_consistency_across_grid_and_seeded_samples() -> None:
    spins = [-0.95, -0.5, 0.0, 0.5, 0.9]
    thetas = [0.2, math.pi / 6.0, math.pi / 3.0, math.pi / 2.0, 2.3, math.pi - 0.2]
    radial_offsets = [0.2, 0.75, 2.0, 8.0, 40.0]

    eye4 = np.eye(4, dtype=np.float64)
    max_identity_residual = 0.0
    max_lu_diff = 0.0

    for chi in spins:
        r_plus = outer_horizon_radius(chi)
        for dr in radial_offsets:
            r = r_plus + dr
            for theta in thetas:
                g = kerr_metric_covariant(r, theta, chi)
                g_inv = kerr_metric_inverse(r, theta, chi)

                assert g.shape == (4, 4) and g.dtype == np.float64
                assert g_inv.shape == (4, 4) and g_inv.dtype == np.float64
                np.testing.assert_array_equal(g, g.T)
                np.testing.assert_array_equal(g_inv, g_inv.T)

                id_res = float(np.max(np.abs(g @ g_inv - eye4)))
                max_identity_residual = max(max_identity_residual, id_res)
                assert id_res <= ATOL_INV_GRID

                lu_inv = sla.inv(g)
                lu_rel = float(np.max(np.abs(g_inv - lu_inv)) / np.max(np.abs(lu_inv)))
                max_lu_diff = max(max_lu_diff, lu_rel)
                np.testing.assert_allclose(g_inv, lu_inv, rtol=RTOL_INV_LU, atol=ATOL_INV_GRID)

    # Fixed-seed random exterior check + stationarity/axisymmetry check
    rng = np.random.default_rng(20261127)
    for _ in range(40):
        chi = float(rng.uniform(-0.95, 0.95))
        r = outer_horizon_radius(chi) + float(rng.uniform(0.25, 30.0))
        theta = float(rng.uniform(0.2, math.pi - 0.2))
        t_coord = float(rng.uniform(-100.0, 100.0))
        phi_coord = float(rng.uniform(-2.0 * math.pi, 2.0 * math.pi))

        g0 = kerr_metric_covariant(r, theta, chi)
        gt = kerr_metric_covariant(r, theta, chi, t=t_coord, phi=phi_coord)
        np.testing.assert_array_equal(g0, gt)

        g_inv = kerr_metric_inverse(r, theta, chi, t=t_coord, phi=phi_coord)
        assert float(np.max(np.abs(gt @ g_inv - eye4))) <= ATOL_INV_GRID


# ---------------------------------------------------------------------------
# E. Independently derived nonzero-spin exact rational fixtures
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("label", "r", "theta", "chi", "cov_fracs", "inv_fracs"),
    [
        (
            "equatorial_prograde_r5_chi0p5",
            5.0,
            math.pi / 2.0,
            0.5,
            {
                (0, 0): Fraction(-3, 5),
                (0, 3): Fraction(-1, 5),
                (1, 1): Fraction(100, 61),
                (2, 2): Fraction(25, 1),
                (3, 3): Fraction(507, 20),
            },
            {
                (0, 0): Fraction(-507, 305),
                (0, 3): Fraction(-4, 305),
                (1, 1): Fraction(61, 100),
                (2, 2): Fraction(1, 25),
                (3, 3): Fraction(12, 305),
            },
        ),
        (
            "northern_off_equatorial_r4_pi3_chi0p5",
            4.0,
            math.pi / 3.0,
            0.5,
            {
                (0, 0): Fraction(-129, 257),
                (0, 3): Fraction(-48, 257),
                (1, 1): Fraction(257, 132),
                (2, 2): Fraction(257, 16),
                (3, 3): Fraction(50403, 4112),
            },
            {
                (0, 0): Fraction(-16801, 8481),
                (0, 3): Fraction(-256, 8481),
                (1, 1): Fraction(132, 257),
                (2, 2): Fraction(16, 257),
                (3, 3): Fraction(688, 8481),
            },
        ),
        (
            "southern_off_equatorial_retrograde_r3_5pi6_chi_neg0p8",
            3.0,
            5.0 * math.pi / 6.0,
            -0.8,
            {
                (0, 0): Fraction(-29, 79),
                (0, 3): Fraction(10, 79),
                (1, 1): Fraction(237, 91),
                (2, 2): Fraction(237, 25),
                (3, 3): Fraction(19239, 7900),
            },
            {
                (0, 0): Fraction(-19239, 7189),
                (0, 3): Fraction(1000, 7189),
                (1, 1): Fraction(91, 237),
                (2, 2): Fraction(25, 237),
                (3, 3): Fraction(2900, 7189),
            },
        ),
    ],
)
def test_independent_exact_rational_nonzero_spin_fixtures(
    label: str,
    r: float,
    theta: float,
    chi: float,
    cov_fracs: dict[tuple[int, int], Fraction],
    inv_fracs: dict[tuple[int, int], Fraction],
) -> None:
    expected_cov = np.zeros((4, 4), dtype=np.float64)
    for (i, j), val in cov_fracs.items():
        expected_cov[i, j] = float(val)
        expected_cov[j, i] = float(val)

    expected_inv = np.zeros((4, 4), dtype=np.float64)
    for (i, j), val in inv_fracs.items():
        expected_inv[i, j] = float(val)
        expected_inv[j, i] = float(val)

    actual_cov = kerr_metric_covariant(r, theta, chi)
    actual_inv = kerr_metric_inverse(r, theta, chi)

    np.testing.assert_allclose(
        actual_cov,
        expected_cov,
        rtol=RTOL_EXACT,
        atol=ATOL_EXACT,
        err_msg=f"Covariant mismatch for {label}",
    )
    np.testing.assert_allclose(
        actual_inv,
        expected_inv,
        rtol=RTOL_EXACT,
        atol=ATOL_EXACT,
        err_msg=f"Inverse mismatch for {label}",
    )


# ---------------------------------------------------------------------------
# F. Spin reversal parity (even diagonal, odd t-phi)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("chi", [0.15, 0.5, 0.9, 0.98])
@pytest.mark.parametrize("theta", [0.4, math.pi / 3.0, math.pi / 2.0, 2.5])
def test_spin_reversal_parity_and_frame_dragging_sign(chi: float, theta: float) -> None:
    r = 3.2
    g_pos = kerr_metric_covariant(r, theta, chi)
    g_neg = kerr_metric_covariant(r, theta, -chi)
    inv_pos = kerr_metric_inverse(r, theta, chi)
    inv_neg = kerr_metric_inverse(r, theta, -chi)

    # Diagonal components are even functions of chi
    for idx in range(4):
        assert g_pos[idx, idx] == pytest.approx(g_neg[idx, idx], rel=RTOL_EXACT, abs=ATOL_EXACT)
        assert inv_pos[idx, idx] == pytest.approx(inv_neg[idx, idx], rel=RTOL_EXACT, abs=ATOL_EXACT)

    # Mixed t-phi components are odd functions of chi; negative for chi > 0, positive for chi < 0
    assert g_pos[0, 3] < 0.0
    assert g_neg[0, 3] > 0.0
    assert inv_pos[0, 3] < 0.0
    assert inv_neg[0, 3] > 0.0
    assert g_neg[0, 3] == pytest.approx(-g_pos[0, 3], rel=RTOL_EXACT, abs=ATOL_EXACT)
    assert inv_neg[0, 3] == pytest.approx(-inv_pos[0, 3], rel=RTOL_EXACT, abs=ATOL_EXACT)


# ---------------------------------------------------------------------------
# G. Metric determinant det(g) = -Sigma^2 sin^2(theta)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("chi", [-0.9, -0.4, 0.0, 0.6, 0.9])
@pytest.mark.parametrize("theta", [0.3, math.pi / 4.0, math.pi / 2.0, 2.2])
@pytest.mark.parametrize("dr", [0.15, 0.8, 5.0])
def test_metric_determinant_matches_closed_form(chi: float, theta: float, dr: float) -> None:
    r = outer_horizon_radius(chi) + dr
    g = kerr_metric_covariant(r, theta, chi)
    sigma = kerr_sigma(r, theta, chi)
    expected_det = -(sigma * sigma) * (math.sin(theta) ** 2)
    actual_det = float(sla.det(g))
    assert actual_det == pytest.approx(expected_det, rel=RTOL_DET_GRID, abs=ATOL_DET_GRID)


# ---------------------------------------------------------------------------
# H. Lorentzian signature (-, +, +, +), including inside the exterior ergoregion
# ---------------------------------------------------------------------------
def test_lorentzian_signature_outside_and_inside_exterior_ergoregion() -> None:
    # Point 1: Strictly inside exterior ergoregion at chi = 0.9, theta = pi/2
    # (r_+ ~ 1.4359 < r = 1.6 < r_E^+ = 2.0 -> g_tt = +0.25 > 0, g^{phi phi} < 0)
    g_ergo_eq = kerr_metric_covariant(1.6, math.pi / 2.0, 0.9)
    inv_ergo_eq = kerr_metric_inverse(1.6, math.pi / 2.0, 0.9)
    assert g_ergo_eq[0, 0] == pytest.approx(0.25, rel=RTOL_EXACT, abs=ATOL_EXACT)
    assert g_ergo_eq[0, 0] > 0.0
    assert inv_ergo_eq[3, 3] < 0.0

    eigs_ergo_eq = np.linalg.eigvalsh(g_ergo_eq)
    assert int(np.sum(eigs_ergo_eq < 0.0)) == 1
    assert int(np.sum(eigs_ergo_eq > 0.0)) == 3

    # Point 2: Off-equatorial exterior ergoregion point (chi = 0.9, theta = pi/3, r = 1.65)
    r_plus = outer_horizon_radius(0.9)
    r_ergo = outer_stationary_limit_radius(math.pi / 3.0, 0.9)
    assert r_plus < 1.65 < r_ergo
    g_ergo_off = kerr_metric_covariant(1.65, math.pi / 3.0, 0.9)
    assert g_ergo_off[0, 0] > 0.0
    eigs_ergo_off = np.linalg.eigvalsh(g_ergo_off)
    assert int(np.sum(eigs_ergo_off < 0.0)) == 1
    assert int(np.sum(eigs_ergo_off > 0.0)) == 3

    # Point 3: Standard exterior region outside stationary-limit surface (g_tt < 0)
    g_far = kerr_metric_covariant(8.0, math.pi / 3.0, 0.9)
    assert g_far[0, 0] < 0.0
    eigs_far = np.linalg.eigvalsh(g_far)
    assert int(np.sum(eigs_far < 0.0)) == 1
    assert int(np.sum(eigs_far > 0.0)) == 3


# ---------------------------------------------------------------------------
# I. Large-distance asymptotic behavior (spherical-polar & weak-field Lense-Thirring)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("r", [100.0, 1000.0, 10000.0])
def test_large_distance_spherical_and_weak_field_asymptotics(r: float) -> None:
    chi = 0.9
    theta = math.pi / 3.0
    sin_t = math.sin(theta)
    sin2 = sin_t * sin_t

    g = kerr_metric_covariant(r, theta, chi)

    # Orthonormal spherical-polar basis transformation J = diag(1, 1, 1/r, 1/(r sin theta))
    j_mat = np.diag([1.0, 1.0, 1.0 / r, 1.0 / (r * sin_t)])
    g_hat = j_mat.T @ g @ j_mat
    eta = np.diag([-1.0, 1.0, 1.0, 1.0])
    assert float(np.max(np.abs(g_hat - eta))) <= 2.5 / r

    # Leading weak-field terms (Visser Eq. 58): Newtonian 2/r and Lense-Thirring -2 chi sin^2(theta)/r
    assert abs(g[0, 0] - (-1.0 + 2.0 / r)) <= 3.0 * (chi * chi) / (r**3)
    assert abs(g[0, 3] - (-2.0 * chi * sin2 / r)) <= 3.0 * (abs(chi) ** 3) / (r**3)
    assert abs(g[1, 1] - (1.0 + 2.0 / r)) <= 5.0 / (r * r)
    assert abs(g[2, 2] / (r * r) - 1.0) <= (chi * chi) / (r * r)
    assert abs(g[3, 3] / (r * r * sin2) - 1.0) <= 2.0 * (chi * chi) / (r * r)


# ---------------------------------------------------------------------------
# J. Invalid inputs & documented domain boundaries
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_scalar", [float("nan"), float("inf"), float("-inf"), True, False, "1.0", None])
def test_non_finite_and_boolean_inputs_are_rejected(bad_scalar: Any) -> None:
    with pytest.raises(ValueError):
        gravitational_radius_meters(bad_scalar)
    with pytest.raises(ValueError):
        outer_horizon_radius(bad_scalar)
    with pytest.raises(ValueError):
        outer_stationary_limit_radius(bad_scalar, 0.5)
    with pytest.raises(ValueError):
        kerr_metric_covariant(bad_scalar, math.pi / 2.0, 0.5)
    with pytest.raises(ValueError):
        kerr_metric_covariant(5.0, bad_scalar, 0.5)
    with pytest.raises(ValueError):
        kerr_metric_covariant(5.0, math.pi / 2.0, bad_scalar)
    with pytest.raises(ValueError):
        kerr_metric_covariant(5.0, math.pi / 2.0, 0.5, t=bad_scalar)
    with pytest.raises(ValueError):
        kerr_metric_covariant(5.0, math.pi / 2.0, 0.5, phi=bad_scalar)


def test_boundary_and_out_of_domain_coordinates_are_rejected() -> None:
    # Extremal and super-extremal spins rejected
    for bad_chi in [-1.0, 1.0, -1.2, 1.2]:
        with pytest.raises(ValueError, match="abs\\(chi\\) < 1"):
            outer_horizon_radius(bad_chi)
        with pytest.raises(ValueError, match="abs\\(chi\\) < 1"):
            kerr_metric_covariant(5.0, math.pi / 2.0, bad_chi)

    # Horizon and interior radii rejected by metric evaluation
    r_plus = outer_horizon_radius(0.9)
    for bad_r in [r_plus, r_plus - 1e-6, 1.0, 0.0, -2.0]:
        with pytest.raises(ValueError, match="outer event horizon"):
            kerr_metric_covariant(bad_r, math.pi / 2.0, 0.9)
        with pytest.raises(ValueError, match="outer event horizon"):
            kerr_metric_inverse(bad_r, math.pi / 2.0, 0.9)

    # Rotation-axis poles (theta = 0, pi) and out-of-range angles rejected by metric evaluation
    for bad_theta in [0.0, math.pi, -0.1, math.pi + 0.1]:
        with pytest.raises(ValueError):
            kerr_metric_covariant(5.0, bad_theta, 0.9)
        with pytest.raises(ValueError):
            kerr_metric_inverse(5.0, bad_theta, 0.9)

    # Stationary-limit helper rejects angles outside [0, pi]
    for bad_theta in [-1e-6, math.pi + 1e-6]:
        with pytest.raises(ValueError):
            outer_stationary_limit_radius(bad_theta, 0.9)


# ---------------------------------------------------------------------------
# K. Approaching supported boundaries (near-horizon, near-axis, high spin)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("chi", [-0.999, 0.9, 0.999])
@pytest.mark.parametrize("dr", [1e-2, 1e-4, 1e-6, 1e-8])
def test_near_horizon_and_high_spin_conditioning_behavior(chi: float, dr: float) -> None:
    r = outer_horizon_radius(chi) + dr
    theta = math.pi / 3.0

    g = kerr_metric_covariant(r, theta, chi)
    g_inv = kerr_metric_inverse(r, theta, chi)
    assert np.all(np.isfinite(g))
    assert np.all(np.isfinite(g_inv))

    cond_g = float(np.linalg.cond(g))
    id_res = float(np.max(np.abs(g @ g_inv - np.eye(4))))
    # Residual scales predictably with condition number rather than staying O(1e-16)
    assert id_res <= 64.0 * np.finfo(np.float64).eps * cond_g


@pytest.mark.parametrize("eps_angle", [1e-2, 1e-4, 1e-6])
def test_near_axis_conditioning_behavior(eps_angle: float) -> None:
    for theta in (eps_angle, math.pi - eps_angle):
        g = kerr_metric_covariant(4.0, theta, 0.9)
        g_inv = kerr_metric_inverse(4.0, theta, 0.9)
        assert np.all(np.isfinite(g))
        assert np.all(np.isfinite(g_inv))

        cond_g = float(np.linalg.cond(g))
        id_res = float(np.max(np.abs(g @ g_inv - np.eye(4))))
        assert id_res <= 64.0 * np.finfo(np.float64).eps * cond_g
