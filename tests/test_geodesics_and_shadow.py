"""Independent physical, analytical, and numerical convergence tests for ray tracing."""

from __future__ import annotations

from decimal import Decimal, getcontext
import math

import numpy as np
import pytest

from beyond_the_event_horizon.geodesics import (
    GeodesicSolverConfig,
    RayOutcome,
    hamiltonian_rhs,
    kerr_inverse_metric_derivatives,
    kerr_radial_potential_predict,
    normalized_hamiltonian_error,
    scaled_carter_drift,
    schwarzschild_shadow_angular_radius,
    trace_null_geodesic,
)
from beyond_the_event_horizon.kerr import kerr_metric_inverse
from beyond_the_event_horizon.observer import (
    PinholeCamera,
    build_zamo_frame,
    initialize_camera_photon,
)


def _complex_step_inverse_metric(r: complex, theta: complex, chi: float) -> np.ndarray:
    """Independent complex-analytic evaluation of g^{mu nu} for complex-step verification."""
    sin_t = np.sin(theta)
    cos_t = np.cos(theta)
    sin2 = sin_t * sin_t
    chi2 = chi * chi
    r2 = r * r
    sigma = r2 + chi2 * (cos_t * cos_t)
    delta = r2 - 2.0 * r + chi2
    big_a = (r2 + chi2) ** 2 - chi2 * delta * sin2
    sigma_delta = sigma * delta

    out = np.zeros((4, 4), dtype=np.complex128)
    out[0, 0] = -big_a / sigma_delta
    out[0, 3] = out[3, 0] = -(2.0 * r * chi) / sigma_delta
    out[1, 1] = delta / sigma
    out[2, 2] = 1.0 / sigma
    out[3, 3] = (delta - chi2 * sin2) / (sigma_delta * sin2)
    return out


# ---------------------------------------------------------------------------
# B. Analytic metric derivatives vs complex-step and finite-difference study
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("r", "theta", "chi"),
    [
        (4.5, math.pi / 2.0, 0.0),
        (5.0, math.pi / 3.0, 0.5),
        (3.2, 1.1, 0.9),
        (6.5, 2.1, -0.8),
        (120.0, math.pi / 3.0, 0.9),
    ],
)
def test_analytic_inverse_metric_derivatives_match_complex_step_and_fd_study(
    r: float,
    theta: float,
    chi: float,
) -> None:
    dg_analytic = kerr_inverse_metric_derivatives(r, theta, chi)
    np.testing.assert_array_equal(dg_analytic[0], np.zeros((4, 4)))
    np.testing.assert_array_equal(dg_analytic[3], np.zeros((4, 4)))

    # 1. Machine-precision complex-step cross-check (zero subtractive cancellation)
    h_cs = 1e-30
    cs_r = np.imag(_complex_step_inverse_metric(r + 1j * h_cs, theta, chi)) / h_cs
    cs_th = np.imag(_complex_step_inverse_metric(r, theta + 1j * h_cs, chi)) / h_cs
    np.testing.assert_allclose(dg_analytic[1], cs_r, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(dg_analytic[2], cs_th, rtol=1e-14, atol=1e-14)

    # 2. Central finite-difference step-size study across h in [1e-2, ..., 1e-7]
    step_sizes = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]
    r_errors: list[float] = []
    th_errors: list[float] = []

    for h in step_sizes:
        fd_r = (kerr_metric_inverse(r + h, theta, chi) - kerr_metric_inverse(r - h, theta, chi)) / (
            2.0 * h
        )
        fd_th = (
            kerr_metric_inverse(r, theta + h, chi) - kerr_metric_inverse(r, theta - h, chi)
        ) / (2.0 * h)
        r_errors.append(float(np.max(np.abs(dg_analytic[1] - fd_r))))
        th_errors.append(float(np.max(np.abs(dg_analytic[2] - fd_th))))

    # Optimal central-FD error is bounded by O(eps^(2/3) * ||g^{-1}||) < 1e-10
    assert min(r_errors) < 1e-10
    assert min(th_errors) < 1e-10
    if r < 20.0:
        assert r_errors[2] < 5e-4 * r_errors[0]
    if abs(math.cos(theta)) > 0.1:
        # From h=1e-2 to h=1e-4 (before FD roundoff floor at large r), O(h^2) drops ~10^4x
        assert th_errors[2] < 5e-4 * th_errors[0]


def test_hamiltonian_rhs_matches_explicit_matrix_contraction() -> None:
    r, theta, chi = 4.2, 1.05, 0.9
    state = np.array([1.2, r, theta, 0.4, -0.97, 0.42, -1.15, 2.35], dtype=np.float64)

    rhs_fast = hamiltonian_rhs(state, chi)
    g_inv = kerr_metric_inverse(r, theta, chi)
    dg_inv = kerr_inverse_metric_derivatives(r, theta, chi)
    p_cov = state[4:]

    dx_expected = g_inv @ p_cov
    dp_expected = -0.5 * np.einsum("mab,a,b->m", dg_inv, p_cov, p_cov)
    expected = np.concatenate([dx_expected, dp_expected])

    np.testing.assert_allclose(rhs_fast, expected, rtol=1e-14, atol=1e-14)


# ---------------------------------------------------------------------------
# C. Schwarzschild (chi = 0) radial, equatorial, captured, and scattered rays
# ---------------------------------------------------------------------------
def test_schwarzschild_radial_inward_and_outward_closed_form_travel_time() -> None:
    r0 = 50.0
    theta0 = math.pi / 3.0
    frame = build_zamo_frame(r0, theta0, 0.0)
    cfg = GeodesicSolverConfig(rtol=1e-11, horizon_buffer=0.05, background_radius=200.0)

    # 1. Purely inward viewing ray (n = -e_r) -> captured at r_cap = 2.05
    ph_in = initialize_camera_photon(frame, np.array([-1.0, 0.0, 0.0]))
    res_in = trace_null_geodesic(ph_in, 0.0, cfg)
    assert res_in.outcome == RayOutcome.CAPTURED_NEAR_HORIZON
    r_cap = 2.0 + cfg.horizon_buffer
    assert res_in.final_state[1] == pytest.approx(r_cap, rel=1e-10, abs=1e-10)
    assert res_in.final_state[2] == pytest.approx(theta0, rel=1e-13, abs=1e-13)
    assert res_in.final_state[3] == pytest.approx(0.0, abs=1e-14)

    # Exact backward coordinate time elapsed: dt = -[(r0 - r_cap) + 2 ln((r0 - 2)/(r_cap - 2))]
    dt_expected_in = -((r0 - r_cap) + 2.0 * math.log((r0 - 2.0) / (r_cap - 2.0)))
    assert res_in.final_state[0] == pytest.approx(dt_expected_in, rel=1e-9, abs=1e-9)
    assert res_in.max_normalized_hamiltonian_error < 1e-11
    assert res_in.max_abs_hamiltonian_error < 1e-9

    # 2. Purely outward viewing ray (n = +e_r) -> escapes directly to r_bg = 200.0
    ph_out = initialize_camera_photon(frame, np.array([1.0, 0.0, 0.0]))
    res_out = trace_null_geodesic(ph_out, 0.0, cfg)
    assert res_out.outcome == RayOutcome.ESCAPED_BACKGROUND
    r_bg = cfg.background_radius
    dt_expected_out = -((r_bg - r0) + 2.0 * math.log((r_bg - 2.0) / (r0 - 2.0)))
    assert res_out.final_state[0] == pytest.approx(dt_expected_out, rel=1e-9, abs=1e-9)
    # Integrated with rtol=1e-11 -> Hamiltonian drift stays well below rtol
    assert res_out.max_abs_hamiltonian_error < 1e-11


def test_schwarzschild_equatorial_captured_and_scattered_turning_point() -> None:
    r0 = 40.0
    frame = build_zamo_frame(r0, math.pi / 2.0, 0.0)
    cfg = GeodesicSolverConfig(rtol=1e-11, background_radius=400.0)
    alpha_crit = schwarzschild_shadow_angular_radius(r0)

    n_cap = PinholeCamera.direction_from_sky_angles(0.7 * alpha_crit, screen_polar_rad=0.0)
    res_cap = trace_null_geodesic(initialize_camera_photon(frame, n_cap), 0.0, cfg)
    assert res_cap.outcome == RayOutcome.CAPTURED_NEAR_HORIZON
    assert res_cap.final_state[2] == pytest.approx(math.pi / 2.0, abs=1e-14)

    n_esc = PinholeCamera.direction_from_sky_angles(1.4 * alpha_crit, screen_polar_rad=0.0)
    ph_esc = initialize_camera_photon(frame, n_esc)
    res_esc = trace_null_geodesic(ph_esc, 0.0, cfg, save_history=True)
    assert res_esc.outcome == RayOutcome.ESCAPED_BACKGROUND
    assert res_esc.final_state[2] == pytest.approx(math.pi / 2.0, abs=1e-14)
    assert res_esc.max_scaled_carter_error < 1e-13
    assert res_esc.max_abs_hamiltonian_error < 1e-11

    b_imp = abs(ph_esc.conserved_lz / ph_esc.conserved_energy)
    cubic_roots = [
        float(rt.real)
        for rt in np.roots([1.0, 0.0, -(b_imp * b_imp), 2.0 * (b_imp * b_imp)])
        if abs(float(rt.imag)) < 1e-10 and float(rt.real) > 3.0
    ]
    expected_periapsis = max(cubic_roots)
    assert abs(res_esc.min_radius - expected_periapsis) < 2e-2


# ---------------------------------------------------------------------------
# D. Schwarzschild shadow benchmark via targeted angular bisection
# ---------------------------------------------------------------------------
def _bisect_shadow_boundary_angle(
    frame_r: float,
    frame_theta: float,
    chi: float,
    screen_polar_rad: float,
    alpha_low: float,
    alpha_high: float,
    cfg: GeodesicSolverConfig,
    iterations: int = 20,
) -> float:
    frame = build_zamo_frame(frame_r, frame_theta, chi)
    lo = alpha_low
    hi = alpha_high

    ph_lo = initialize_camera_photon(
        frame, PinholeCamera.direction_from_sky_angles(lo, screen_polar_rad)
    )
    ph_hi = initialize_camera_photon(
        frame, PinholeCamera.direction_from_sky_angles(hi, screen_polar_rad)
    )
    assert trace_null_geodesic(ph_lo, chi, cfg).outcome == RayOutcome.CAPTURED_NEAR_HORIZON
    assert trace_null_geodesic(ph_hi, chi, cfg).outcome == RayOutcome.ESCAPED_BACKGROUND

    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        ph_mid = initialize_camera_photon(
            frame, PinholeCamera.direction_from_sky_angles(mid, screen_polar_rad)
        )
        res_mid = trace_null_geodesic(ph_mid, chi, cfg)
        if res_mid.outcome == RayOutcome.CAPTURED_NEAR_HORIZON:
            lo = mid
        elif res_mid.outcome == RayOutcome.ESCAPED_BACKGROUND:
            hi = mid
        else:  # pragma: no cover
            raise AssertionError(f"Unexpected outcome {res_mid.outcome} at alpha={mid}")
    return 0.5 * (lo + hi)


@pytest.mark.parametrize("r_obs", [100.0, 10.0])
@pytest.mark.parametrize("screen_polar", [0.0, 0.35 * math.pi, 1.25 * math.pi])
def test_schwarzschild_shadow_angular_radius_matches_synge_formula(
    r_obs: float,
    screen_polar: float,
) -> None:
    # Independent 50-digit Decimal calculation of asin(3*sqrt(3)*sqrt(1 - 2/r_obs)/r_obs)
    getcontext().prec = 50
    r_dec = Decimal(str(r_obs))
    sin_dec = (
        Decimal("3") * Decimal("3").sqrt() * (Decimal("1") - Decimal("2") / r_dec).sqrt()
    ) / r_dec
    expected_alpha = math.asin(float(sin_dec))

    assert schwarzschild_shadow_angular_radius(r_obs) == pytest.approx(
        expected_alpha, rel=1e-14, abs=1e-14
    )
    # Shadow angular radius is >> naive Euclidean horizon angle 2 / r_obs (> 2.5x at large r_obs)
    if r_obs >= 50.0:
        assert expected_alpha > 2.5 * (2.0 / r_obs)
    else:
        assert expected_alpha > 2.4 * (2.0 / r_obs)

    cfg = GeodesicSolverConfig(rtol=1e-10, background_radius=max(500.0, 5.0 * r_obs))
    numerical_alpha = _bisect_shadow_boundary_angle(
        r_obs,
        math.radians(60.0),
        0.0,
        screen_polar,
        0.90 * expected_alpha,
        1.10 * expected_alpha,
        cfg,
        iterations=15,
    )
    assert abs(numerical_alpha - expected_alpha) < 5e-6


# ---------------------------------------------------------------------------
# E. Kerr (+0.9, -0.9, +0.5) checks vs independent separated radial potential
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("chi", [0.9, -0.9, 0.5])
def test_kerr_trajectories_match_independent_radial_potential_oracle(chi: float) -> None:
    frame = build_zamo_frame(100.0, math.radians(60.0), chi)
    cfg = GeodesicSolverConfig(rtol=1e-10, background_radius=1000.0)

    # Non-meridional polar directions so L_z != 0 avoids the exact coordinate pole
    test_angles = [0.015, 0.035, 0.068, 0.090]
    polar_dirs = [0.0, 0.35 * math.pi, math.pi, 1.35 * math.pi]

    for alpha in test_angles:
        for polar in polar_dirs:
            n_vec = PinholeCamera.direction_from_sky_angles(alpha, polar)
            ph = initialize_camera_photon(frame, n_vec)

            oracle = kerr_radial_potential_predict(ph, chi)
            res = trace_null_geodesic(ph, chi, cfg)

            assert res.outcome == oracle.predicted_outcome
            assert res.max_normalized_hamiltonian_error < 1e-9
            assert res.max_scaled_carter_error < 1e-9
            if res.outcome == RayOutcome.ESCAPED_BACKGROUND:
                # Global error over ~50-100 DOP853 steps at local rtol=1e-10 stays < 1e-9
                assert res.max_abs_hamiltonian_error < 1e-9
            else:
                # Plunging rays reach r_+ + 0.01 where individual terms 0.5*g^{rr}*p_r^2 ~ 1.7e3,
                # so normalized error ~7e-11 corresponds to raw |H| ~ 1.2e-7 (< 5e-7).
                assert res.max_abs_hamiltonian_error < 5e-7

            if oracle.turning_point_radius is not None:
                assert res.min_radius >= oracle.turning_point_radius - 1e-6
                assert abs(res.min_radius - oracle.turning_point_radius) < 0.08


def test_kerr_shadow_prograde_retrograde_asymmetry_and_spin_reversal() -> None:
    r_obs = 100.0
    theta_obs = math.radians(60.0)
    cfg = GeodesicSolverConfig(rtol=1e-10, background_radius=1000.0)
    alpha_schw = schwarzschild_shadow_angular_radius(r_obs)

    # At chi = +0.9, screen-left (polar = pi) is corotating (flattened inward -> ~0.033 rad),
    # while screen-right (polar = 0) is counter-rotating (shifted outward -> ~0.065 rad).
    left_pos = _bisect_shadow_boundary_angle(
        r_obs, theta_obs, 0.9, math.pi, 0.024, 0.045, cfg, iterations=18
    )
    right_pos = _bisect_shadow_boundary_angle(
        r_obs, theta_obs, 0.9, 0.0, 0.052, 0.072, cfg, iterations=18
    )
    assert left_pos < alpha_schw < right_pos
    assert (right_pos - left_pos) > 0.025

    # Reversing spin to chi = -0.9 mirror-swaps the left and right shadow boundary angles
    left_neg = _bisect_shadow_boundary_angle(
        r_obs, theta_obs, -0.9, math.pi, 0.052, 0.072, cfg, iterations=18
    )
    right_neg = _bisect_shadow_boundary_angle(
        r_obs, theta_obs, -0.9, 0.0, 0.024, 0.045, cfg, iterations=18
    )
    assert left_neg == pytest.approx(right_pos, rel=1e-4, abs=5e-6)
    assert right_neg == pytest.approx(left_pos, rel=1e-4, abs=5e-6)


# ---------------------------------------------------------------------------
# F. Convergence across 3 tolerances, near-critical rays, buffer/sphere
#    sensitivity, and explicit boundary/budget handling
# ---------------------------------------------------------------------------
def test_solver_convergence_across_three_tolerances_for_easy_and_near_critical_rays() -> None:
    r_obs = 100.0
    theta_obs = math.radians(60.0)
    chi = 0.9
    frame = build_zamo_frame(r_obs, theta_obs, chi)

    crit_right = _bisect_shadow_boundary_angle(
        r_obs,
        theta_obs,
        chi,
        0.0,
        0.052,
        0.072,
        GeodesicSolverConfig(rtol=1e-10, background_radius=1000.0),
        iterations=18,
    )
    easy_angle = crit_right + 0.015
    near_crit_angle = crit_right + 2.0e-4

    ref_cfg = GeodesicSolverConfig(rtol=1e-13, background_radius=1000.0)
    tolerances = [1e-6, 1e-9, 1e-12]

    for angle, max_endpoint_tol in ((easy_angle, 1e-8), (near_crit_angle, 1e-6)):
        ph = initialize_camera_photon(
            frame, PinholeCamera.direction_from_sky_angles(angle, 0.0)
        )
        ref = trace_null_geodesic(ph, chi, ref_cfg)
        assert ref.outcome == RayOutcome.ESCAPED_BACKGROUND

        endpoint_diffs: list[float] = []
        h_errs: list[float] = []
        q_errs: list[float] = []
        for rtol in tolerances:
            res = trace_null_geodesic(
                ph, chi, GeodesicSolverConfig(rtol=rtol, background_radius=1000.0)
            )
            assert res.outcome == RayOutcome.ESCAPED_BACKGROUND
            diff = float(np.linalg.norm(res.final_state[2:4] - ref.final_state[2:4]))
            endpoint_diffs.append(diff)
            h_errs.append(res.max_abs_hamiltonian_error)
            q_errs.append(res.max_scaled_carter_error)

        assert endpoint_diffs[-1] < 1e-3 * endpoint_diffs[0]
        assert endpoint_diffs[-1] < max_endpoint_tol
        assert h_errs[-1] < 1e-9
        assert q_errs[-1] < 1e-9


def test_near_horizon_buffer_and_background_sphere_sensitivity() -> None:
    frame = build_zamo_frame(100.0, math.radians(60.0), 0.9)

    # 1. Near-horizon buffer sensitivity across 3 orders of magnitude (captured prograde ray)
    ph_cap = initialize_camera_photon(
        frame, PinholeCamera.direction_from_sky_angles(0.022, math.pi)
    )
    outcomes_buf = [
        trace_null_geodesic(
            ph_cap, 0.9, GeodesicSolverConfig(rtol=1e-10, horizon_buffer=buf)
        ).outcome
        for buf in (1e-1, 1e-2, 1e-3, 1e-4)
    ]
    assert all(out == RayOutcome.CAPTURED_NEAR_HORIZON for out in outcomes_buf)

    # 2. Finite background sphere sensitivity (500 vs 1000 vs 2000 r_g)
    ph_esc = initialize_camera_photon(
        frame, PinholeCamera.direction_from_sky_angles(0.080, 0.3)
    )
    res_500 = trace_null_geodesic(
        ph_esc, 0.9, GeodesicSolverConfig(rtol=1e-10, background_radius=500.0)
    )
    res_1000 = trace_null_geodesic(
        ph_esc, 0.9, GeodesicSolverConfig(rtol=1e-10, background_radius=1000.0)
    )
    res_2000 = trace_null_geodesic(
        ph_esc, 0.9, GeodesicSolverConfig(rtol=1e-10, background_radius=2000.0)
    )
    assert (
        res_500.outcome
        == res_1000.outcome
        == res_2000.outcome
        == RayOutcome.ESCAPED_BACKGROUND
    )
    diff_500_1000 = abs(float(res_1000.final_state[3] - res_500.final_state[3]))
    diff_1000_2000 = abs(float(res_2000.final_state[3] - res_1000.final_state[3]))
    assert diff_1000_2000 < diff_500_1000


def test_polar_axis_boundary_and_budget_exhaustion_are_never_misclassified_as_captured() -> None:
    # 1. Meridional Schwarzschild ray aimed northward (L_z = 0, crosses theta -> 0)
    frame_schw = build_zamo_frame(30.0, 0.35, 0.0)
    n_pole = PinholeCamera.direction_from_sky_angles(0.35 * math.pi, 0.5 * math.pi)
    ph_pole = initialize_camera_photon(frame_schw, n_pole)
    res_pole = trace_null_geodesic(
        ph_pole, 0.0, GeodesicSolverConfig(rtol=1e-10, axis_buffer=1e-4, background_radius=500.0)
    )
    assert res_pole.outcome == RayOutcome.UNSUPPORTED_COORDINATE_BOUNDARY
    assert res_pole.outcome != RayOutcome.CAPTURED_NEAR_HORIZON

    # 2. Affine span exhaustion
    frame_kerr = build_zamo_frame(100.0, math.radians(60.0), 0.9)
    ph_normal = initialize_camera_photon(frame_kerr, np.array([-1.0, 0.0, 0.0]))
    res_short_span = trace_null_geodesic(
        ph_normal, 0.9, GeodesicSolverConfig(rtol=1e-10, max_affine_span=5.0)
    )
    assert res_short_span.outcome == RayOutcome.BUDGET_EXHAUSTED
    assert res_short_span.outcome != RayOutcome.CAPTURED_NEAR_HORIZON

    # 3. RHS evaluation budget exhaustion
    res_short_evals = trace_null_geodesic(
        ph_normal, 0.9, GeodesicSolverConfig(rtol=1e-10, max_rhs_evaluations=20)
    )
    assert res_short_evals.outcome == RayOutcome.BUDGET_EXHAUSTED
    assert res_short_evals.outcome != RayOutcome.CAPTURED_NEAR_HORIZON


def test_reconciled_invariant_denominators_and_localized_radial_turning_point() -> None:
    """Verify exact invariant denominators and localized p_r=0 turning point vs sampled knot min."""
    from scipy.integrate import solve_ivp
    from scipy.optimize import brentq

    frame = build_zamo_frame(100.0, math.radians(60.0), 0.9)
    n_vec = PinholeCamera.direction_from_sky_angles(0.072, 0.25 * math.pi)
    ph = initialize_camera_photon(frame, n_vec)
    cfg = GeodesicSolverConfig(rtol=1e-11, background_radius=1000.0)

    oracle = kerr_radial_potential_predict(ph, 0.9)
    assert oracle.turning_point_radius is not None

    res = trace_null_geodesic(ph, 0.9, cfg, save_history=True)
    assert res.outcome == RayOutcome.ESCAPED_BACKGROUND
    assert res.turning_point_radius is not None

    # 1. Localized p_r = 0 turning point agrees with exact algebraic quartic root R(r)=0
    #    to ~1e-10 r_g, whereas discrete sampled knot min_radius is coarser (>= turning_point).
    loc_err = abs(res.turning_point_radius - oracle.turning_point_radius)
    sampled_err = abs(res.min_radius - oracle.turning_point_radius)
    assert loc_err < 1e-9
    assert res.min_radius >= res.turning_point_radius - 1e-12
    assert loc_err < sampled_err

    # 2. Cross-check event localization against independent dense-output brentq on p_r(lam) = 0
    sol_dense = solve_ivp(
        lambda _lam, y: hamiltonian_rhs(y, 0.9),
        t_span=(0.0, res.final_affine_parameter),
        y0=ph.state_vector,
        method="DOP853",
        rtol=cfg.rtol,
        atol=cfg.resolved_atol(),
        dense_output=True,
    )
    pr_vals = sol_dense.y[5, :]
    sign_idx = int(np.where(pr_vals[:-1] * pr_vals[1:] <= 0.0)[0][0])
    lam_turn = brentq(
        lambda l_val: float(sol_dense.sol(l_val)[5]),
        float(sol_dense.t[sign_idx]),
        float(sol_dense.t[sign_idx + 1]),
        xtol=1e-13,
    )
    r_dense_turn = float(sol_dense.sol(lam_turn)[1])
    assert res.turning_point_radius == pytest.approx(r_dense_turn, rel=1e-12, abs=1e-12)

    # 3. Verify exact normalized Hamiltonian 1-norm denominator and scaled Carter denominator
    r_test, th_test, chi_test = 2.1, 1.1, 0.9
    p_test = np.array([-0.96, 3.5, -0.8, 1.7], dtype=np.float64)
    g_inv = kerr_metric_inverse(r_test, th_test, chi_test)
    terms = [
        0.5 * abs(g_inv[0, 0] * p_test[0] ** 2),
        abs(g_inv[0, 3] * p_test[0] * p_test[3]),
        0.5 * abs(g_inv[1, 1] * p_test[1] ** 2),
        0.5 * abs(g_inv[2, 2] * p_test[2] ** 2),
        0.5 * abs(g_inv[3, 3] * p_test[3] ** 2),
    ]
    h_exact = float(0.5 * (p_test @ g_inv @ p_test))
    expected_norm_h = abs(h_exact) / max(1.0, sum(terms))
    assert normalized_hamiltonian_error(r_test, th_test, p_test, chi_test) == pytest.approx(
        expected_norm_h, rel=1e-14, abs=1e-15
    )
    assert scaled_carter_drift(2.5, 2.0, 0.96) == pytest.approx(
        0.5 / max(1.0, 2.0, 0.96**2), rel=1e-15
    )

