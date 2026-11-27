"""Robust equatorial-crossing detection: synthetic event logic and actual Kerr trajectories."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq

from beyond_the_event_horizon.batch import (
    BATCHED_ENGINE_NAME,
    batched_intersection_settings,
    compute_disk_transfer_map_batched,
    polar_crossing_schedule,
    scheduled_crossings_in_interval,
    trace_photons_batched,
)
from beyond_the_event_horizon.disk import ThinDiskModel
from beyond_the_event_horizon.geodesics import GeodesicSolverConfig
from beyond_the_event_horizon.observer import PinholeCamera, build_zamo_frame, initialize_camera_photon
from beyond_the_event_horizon.transfer import (
    DISK_STATUS_TO_CODE,
    DiskRayStatus,
    compute_disk_transfer_map,
    evaluate_disk_emission_on_transfer_map,
    evaluate_emission_for_rays,
    make_first_light_camera,
    trace_ray_with_thin_disk,
    validate_transfer_map_compatibility,
)

CODE = DISK_STATUS_TO_CODE
CFG = GeodesicSolverConfig(rtol=1e-10, background_radius=1000.0)
STRICT = GeodesicSolverConfig(rtol=1e-12, max_step=1.0, background_radius=1000.0, max_rhs_evaluations=2_000_000)


def _photon(chi: float, inc_rad: float, alpha: float, polar: float):  # noqa: ANN202
    frame = build_zamo_frame(100.0, inc_rad, chi)
    return initialize_camera_photon(frame, PinholeCamera.direction_from_sky_angles(alpha, polar))


# ---------------------------------------------------------------------------
# Synthetic event-detection logic (no ray tracing)
# ---------------------------------------------------------------------------
def test_two_crossings_inside_one_step_with_same_side_endpoints_are_both_counted() -> None:
    # theta - pi/2 = A sin(2 pi (tau - 0.3) / 1.0): crossings at tau = 0.3, 0.8, 1.3, ...
    tau_first, period = np.array([0.3]), np.array([0.5])
    tau_a, tau_b = np.array([0.2]), np.array([0.85])
    side = lambda t: math.sin(2.0 * math.pi * (t - 0.3))  # noqa: E731
    assert (side(0.2) < 0) == (side(0.85) < 0)  # an endpoint sign test sees nothing here
    n_lo, count = scheduled_crossings_in_interval(tau_a, tau_b, tau_first, period)
    assert (int(n_lo[0]), int(count[0])) == (0, 2)  # crossings n = 0, 1 processed in backward order


def test_step_boundary_roots_are_counted_exactly_once() -> None:
    rng = np.random.default_rng(12345)
    tau_first, period = 0.37, 0.41
    for _ in range(50):
        cuts = np.sort(rng.uniform(0.0, 9.0, size=40))
        cuts = np.concatenate([[0.0], cuts, [9.0]])
        cuts[5] = tau_first + 3 * period  # place a root exactly on a step boundary
        cuts = np.sort(cuts)
        _, count = scheduled_crossings_in_interval(
            cuts[:-1], cuts[1:], np.full(cuts.size - 1, tau_first), np.full(cuts.size - 1, period)
        )
        expected = int(np.floor((9.0 - tau_first) / period)) + 1
        assert int(count.sum()) == expected


def test_non_crossing_and_grazing_schedules() -> None:
    # Q < 0 (vortical) never crosses; a ray starting 1e-14 rad off the plane at a turning point is grazing.
    sched = polar_crossing_schedule(
        np.array([math.radians(60.0), 0.5 * math.pi - 1e-14]),
        np.array([0.0, 0.0]),
        np.array([1.0, 1.0]),
        np.array([0.0, 3.0]),
        0.9,
    )
    assert not bool(sched["crosses"][0]) and math.isnan(float(sched["period"][0]))
    _, count = scheduled_crossings_in_interval(np.array([0.0]), np.array([1e6]), sched["tau_first"][:1], sched["period"][:1])
    assert int(count[0]) == 0
    assert bool(sched["crosses"][1]) and math.sqrt(float(sched["carter_q"][1])) <= 1e-12


QUAD_ENDPOINT_WARNING = "ignore::scipy.integrate.IntegrationWarning"  # integrable 1/sqrt endpoint singularities


@pytest.mark.filterwarnings(QUAD_ENDPOINT_WARNING)
@pytest.mark.parametrize("chi", [0.0, 0.5, 0.9, -0.7])
@pytest.mark.parametrize("inc_deg", [20.0, 60.0, 89.9999])
def test_elliptic_schedule_matches_direct_quadrature(chi: float, inc_deg: float) -> None:
    for alpha, polar in ((0.06, 0.0), (0.05, 0.7), (0.1, 2.0), (0.2, 3.3)):  # polar 0: starts at a turning point
        y = _photon(chi, math.radians(inc_deg), alpha, polar).state_vector
        e, lz, th0, pth = -y[4], y[7], y[2], y[6]
        s = polar_crossing_schedule(np.array([th0]), np.array([pth]), np.array([e]), np.array([lz]), chi)
        q = float(s["carter_q"][0])
        c = (chi * e) ** 2
        b = q + lz * lz - c
        poly = lambda u: q - b * u * u - c * u**4  # noqa: E731
        u_t = math.sqrt(max(np.roots([c, b, -q]).real.max(), 0.0)) if c > 0 else math.sqrt(q / b)
        integral = lambda hi: quad(lambda u: 1 / math.sqrt(max(poly(u), 1e-300)), 0.0, hi, limit=400)[0]  # noqa: E731
        quarter = integral(u_t)
        u0 = math.cos(th0)
        first = integral(abs(u0)) if u0 * pth < 0 else 2 * quarter - integral(abs(u0))
        assert float(s["period"][0]) == pytest.approx(2 * quarter, rel=1e-9)
        assert float(s["tau_first"][0]) == pytest.approx(first, rel=1e-9)


# ---------------------------------------------------------------------------
# Actual Kerr trajectories
# ---------------------------------------------------------------------------
def _integrator_free_first_crossing_radius(ph, chi: float, r_guess: float) -> float:  # noqa: ANN001
    """First equatorial-crossing radius from Mino-time quadratures only (no ODE integration)."""
    y = ph.state_vector
    e, lz, th0, pth, r0 = -y[4], y[7], y[2], y[6], y[1]
    u0 = math.cos(th0)
    q = pth * pth + u0 * u0 * (lz * lz / math.sin(th0) ** 2 - (chi * e) ** 2)
    c = (chi * e) ** 2
    b = q + lz * lz - c
    poly = lambda u: q - b * u * u - c * u**4  # noqa: E731
    u_t = math.sqrt(max(np.roots([c, b, -q]).real.max(), 0.0)) if c > 0 else math.sqrt(q / b)
    pint = lambda hi: quad(lambda u: 1 / math.sqrt(max(poly(u), 1e-300)), 0.0, hi, limit=400, epsabs=1e-15, epsrel=1e-13)[0]  # noqa: E731
    tau1 = pint(abs(u0)) if u0 * pth < 0 else 2 * pint(u_t) - pint(abs(u0))
    rad = lambda r: (e * (r * r + chi * chi) - chi * lz) ** 2 - (r * r - 2 * r + chi * chi) * (q + (lz - chi * e) ** 2)  # noqa: E731
    grid = np.linspace(r0, 1.5, 20000)
    vals = np.array([rad(g) for g in grid])
    turn = np.flatnonzero((vals[:-1] > 0) & (vals[1:] <= 0))
    r_p = brentq(rad, grid[turn[0] + 1], grid[turn[0]], xtol=1e-15) if turn.size else None

    def tau_in(r: float) -> float:
        if r_p is None:
            return quad(lambda x: 1 / math.sqrt(rad(x)), r, r0, epsabs=1e-15, epsrel=1e-13, limit=500)[0]
        f = lambda t: 2 * t / math.sqrt(max(rad(r_p + t * t), 1e-300))  # noqa: E731
        return quad(f, math.sqrt(r - r_p), math.sqrt(r0 - r_p), epsabs=1e-15, epsrel=1e-13, limit=500)[0]

    if r_p is None or tau1 <= tau_in(r_p):
        lo = max(r_p if r_p is not None else 1.5, r_guess - 0.5)
        return brentq(lambda r: tau_in(r) - tau1, lo + 1e-12, r0 - 1e-9, xtol=1e-14)
    tau_p = tau_in(r_p)
    return brentq(lambda r: 2 * tau_p - tau_in(r) - tau1, r_p + 1e-12, r0 - 1e-9, xtol=1e-14)


@pytest.mark.filterwarnings(QUAD_ENDPOINT_WARNING)
@pytest.mark.parametrize(
    ("chi", "inc_rad", "alpha"),
    [
        (0.9, 0.5 * math.pi - 1e-6, 0.06),  # nearly grazing, inbound
        (0.9, 0.5 * math.pi - 1e-6, 0.3),  # nearly grazing, after closest approach
        (0.9, math.radians(60.0), 0.06),
        (0.5, math.radians(80.0), 0.3),
    ],
)
def test_first_hit_matches_integrator_free_mino_solution(chi: float, inc_rad: float, alpha: float) -> None:
    ph = _photon(chi, inc_rad, alpha, 0.0)
    r_in = float(ThinDiskModel(chi=chi, r_out_rg=30.0).r_in_rg)  # type: ignore[arg-type]
    bat = trace_photons_batched([ph], chi, r_in, 30.0, STRICT)
    ref = trace_ray_with_thin_disk(ph, chi, r_in, 30.0, STRICT)
    assert int(bat["status_codes"][0]) == CODE[DiskRayStatus.DISK_HIT] and ref.hit is not None
    assert int(bat["prior_equatorial_crossings"][0]) == 0 == ref.prior_equatorial_crossings
    exact = _integrator_free_first_crossing_radius(ph, chi, float(bat["hit_radius_rg"][0]))
    assert float(bat["hit_radius_rg"][0]) == pytest.approx(exact, abs=1e-9)
    # The scalar reference's sampled theta scan is measurably less precise near grazing (~6e-10 r_g).
    assert ref.hit.radius == pytest.approx(exact, abs=5e-9)


@pytest.mark.parametrize(
    ("alpha", "polar"),
    [(0.035, 2.5307274153917776), (0.033, 2.6179938779914944), (0.031, 3.0543261909900767)],
)
def test_material_hits_after_empty_crossings_match_strict_reference(alpha: float, polar: float) -> None:
    chi = 0.9
    disk = ThinDiskModel(chi=chi, r_out_rg=30.0)
    r_in = float(disk.r_in_rg)  # type: ignore[arg-type]
    ph = _photon(chi, math.radians(60.0), alpha, polar)
    ref = trace_ray_with_thin_disk(ph, chi, r_in, 30.0, STRICT)
    bat = trace_photons_batched([ph], chi, r_in, 30.0, CFG)
    assert ref.status == DiskRayStatus.DISK_HIT and ref.hit is not None
    assert ref.prior_equatorial_crossings >= 1
    assert int(bat["status_codes"][0]) == CODE[DiskRayStatus.DISK_HIT]
    assert int(bat["prior_equatorial_crossings"][0]) == ref.prior_equatorial_crossings
    assert int(bat["surface_side_code"][0]) == ref.hit.surface_side_code
    assert float(bat["hit_radius_rg"][0]) == pytest.approx(ref.hit.radius, abs=1e-7)
    # momentum: conserved components exact, p_r / p_theta at the hit, frequency shift and radiance
    np.testing.assert_allclose(bat["hit_momentum_covariant"][0], ref.hit.momentum_covariant, rtol=0.0, atol=1e-7)
    u_obs = build_zamo_frame(100.0, math.radians(60.0), chi).four_velocity
    ev = [
        evaluate_emission_for_rays(
            np.array([CODE[DiskRayStatus.DISK_HIT]], dtype=np.uint8),
            np.array([r]),
            ph.momentum_coord_covariant[None, :],
            p[None, :],
            u_obs,
            disk,
        )
        for r, p in ((float(bat["hit_radius_rg"][0]), bat["hit_momentum_covariant"][0]), (ref.hit.radius, ref.hit.momentum_covariant))
    ]
    assert float(ev[0].frequency_shift_g[0]) == pytest.approx(float(ev[1].frequency_shift_g[0]), rel=1e-8)
    assert float(ev[0].observed_bolometric_intensity_w_m2_sr[0]) == pytest.approx(
        float(ev[1].observed_bolometric_intensity_w_m2_sr[0]), rel=1e-7
    )


@pytest.mark.parametrize("alpha_c, polar", [(0.06527482777088155, 0.0), (0.03065161952177732, math.pi)])
def test_near_critical_captured_and_escaping_rays_match_strict_reference(alpha_c: float, polar: float) -> None:
    """Shadow-edge rays (disk moved out of the way so every crossing is empty): outcomes and full crossing counts."""
    chi = 0.9
    for d_alpha, expected in ((-1e-6, DiskRayStatus.CAPTURED_NEAR_HORIZON), (1e-6, DiskRayStatus.ESCAPED_BACKGROUND)):
        ph = _photon(chi, math.radians(60.0), alpha_c + d_alpha, polar)
        ref = trace_ray_with_thin_disk(ph, chi, 900.0, 901.0, STRICT)
        bat = trace_photons_batched([ph], chi, 900.0, 901.0, CFG)
        assert ref.status == expected
        assert int(bat["status_codes"][0]) == CODE[expected]
        assert int(bat["prior_equatorial_crossings"][0]) == ref.prior_equatorial_crossings
        assert ref.prior_equatorial_crossings >= 2  # near-critical rays wind around before deciding


@pytest.mark.parametrize(("chi", "inc_deg"), [(0.9, 60.0), (0.5, 30.0), (-0.7, 75.0), (0.0, 85.0)])
def test_batched_matches_reference_across_spins_and_inclinations(chi: float, inc_deg: float) -> None:
    disk = ThinDiskModel(chi=chi, orbital_sense=1, r_out_rg=30.0)
    r_in = float(disk.r_in_rg)  # type: ignore[arg-type]
    cam = make_first_light_camera(width=6, height=4, inclination_deg=inc_deg)
    ref = compute_disk_transfer_map(cam, chi, r_in, 30.0, CFG)
    bat = compute_disk_transfer_map_batched(cam, chi, r_in, 30.0, CFG)
    np.testing.assert_array_equal(bat.status_codes, ref.status_codes)
    np.testing.assert_array_equal(bat.prior_equatorial_crossings, ref.prior_equatorial_crossings)
    hits = ref.status_codes == CODE[DiskRayStatus.DISK_HIT]
    np.testing.assert_array_equal(bat.surface_side_code[hits], ref.surface_side_code[hits])
    np.testing.assert_allclose(bat.hit_radius_rg[hits], ref.hit_radius_rg[hits], rtol=0.0, atol=1e-7)
    e_ref = evaluate_disk_emission_on_transfer_map(ref, disk)
    e_bat = evaluate_disk_emission_on_transfer_map(bat, disk)
    np.testing.assert_allclose(e_bat.frequency_shift_g, e_ref.frequency_shift_g, rtol=1e-8, equal_nan=True)
    np.testing.assert_allclose(
        e_bat.observed_bolometric_intensity_w_m2_sr, e_ref.observed_bolometric_intensity_w_m2_sr, rtol=1e-7
    )
    assert int(bat.fallback_used.sum()) == 0


def test_exhausted_localization_is_unresolved_not_a_hit_or_dark_pixel() -> None:
    chi = 0.9
    disk = ThinDiskModel(chi=chi, r_out_rg=30.0)
    r_in = float(disk.r_in_rg)  # type: ignore[arg-type]
    ph = _photon(chi, math.radians(60.0), 0.12, math.pi)
    out = trace_photons_batched([ph], chi, r_in, 30.0, CFG, localization_max_iter=1, fallback=False)
    assert int(out["status_codes"][0]) == CODE[DiskRayStatus.UNRESOLVED_CROSSING]
    assert math.isnan(float(out["hit_radius_rg"][0]))
    ev = evaluate_emission_for_rays(
        out["status_codes"], out["hit_radius_rg"], out["observer_momentum_covariant"],
        out["hit_momentum_covariant"], build_zamo_frame(100.0, math.radians(60.0), chi).four_velocity, disk,
    )
    assert math.isnan(float(ev.observed_bolometric_intensity_w_m2_sr[0]))  # never silently black

    # With the fallback enabled the stricter retry resolves it, and the retry is recorded.
    out_fb = trace_photons_batched([ph], chi, r_in, 30.0, CFG, localization_max_iter=1, fallback=True)
    assert int(out_fb["fallback_used"][0]) == 1
    ref = trace_ray_with_thin_disk(ph, chi, r_in, 30.0, CFG)
    assert ref.hit is not None
    assert int(out_fb["status_codes"][0]) == CODE[DiskRayStatus.DISK_HIT]
    assert float(out_fb["hit_radius_rg"][0]) == pytest.approx(ref.hit.radius, abs=1e-7)


def test_loose_tolerance_triggers_recorded_fallback_or_explicit_unresolved() -> None:
    chi = 0.9
    r_in = float(ThinDiskModel(chi=chi, r_out_rg=30.0).r_in_rg)  # type: ignore[arg-type]
    cam = make_first_light_camera(width=8, height=5)
    tmap = compute_disk_transfer_map_batched(cam, chi, r_in, 30.0, GeodesicSolverConfig(rtol=1e-6, background_radius=1000.0))
    ref = compute_disk_transfer_map(cam, chi, r_in, 30.0, CFG)
    assert int(tmap.fallback_used.sum()) > 0
    resolved = tmap.status_codes != CODE[DiskRayStatus.UNRESOLVED_CROSSING]
    np.testing.assert_array_equal(tmap.status_codes[resolved], ref.status_codes[resolved])


def test_coordinate_axis_and_budget_terminations() -> None:
    chi = 0.9
    r_in = float(ThinDiskModel(chi=chi, r_out_rg=30.0).r_in_rg)  # type: ignore[arg-type]
    axis_ray = _photon(chi, math.radians(89.5), 0.05, 0.5 * math.pi)  # L = 0: passes over the pole
    ref = trace_ray_with_thin_disk(axis_ray, chi, r_in, 30.0, CFG)
    bat = trace_photons_batched([axis_ray], chi, r_in, 30.0, CFG)
    assert ref.status == DiskRayStatus.UNSUPPORTED_COORDINATE_BOUNDARY
    assert int(bat["status_codes"][0]) == CODE[DiskRayStatus.UNSUPPORTED_COORDINATE_BOUNDARY]

    ray = _photon(chi, math.radians(60.0), 0.2, 0.0)
    for cfg in (dataclasses.replace(CFG, max_rhs_evaluations=200), dataclasses.replace(CFG, max_affine_span=5.0)):
        out = trace_photons_batched([ray], chi, r_in, 30.0, cfg)
        assert int(out["status_codes"][0]) == CODE[DiskRayStatus.BUDGET_EXHAUSTED]


def test_intersection_controls_and_engine_invalidate_cached_geometry() -> None:
    chi = 0.9
    disk = ThinDiskModel(chi=chi, r_out_rg=30.0)
    r_in = float(disk.r_in_rg)  # type: ignore[arg-type]
    cam = make_first_light_camera(width=2, height=2)
    tmap = compute_disk_transfer_map_batched(cam, chi, r_in, 30.0, CFG)
    validate_transfer_map_compatibility(
        tmap, disk, camera=cam, solver_cfg=CFG, engine=BATCHED_ENGINE_NAME,
        intersection_settings=batched_intersection_settings(),
    )
    for changed in (
        batched_intersection_settings(localization_max_iter=10),
        batched_intersection_settings(schedule_residual_tol_rad=1e-9),
        batched_intersection_settings(fallback=False),
    ):
        with pytest.raises(ValueError, match="intersection settings"):
            evaluate_disk_emission_on_transfer_map(tmap, disk, intersection_settings=changed)
    with pytest.raises(ValueError, match="engine"):
        evaluate_disk_emission_on_transfer_map(tmap, disk, engine="reference_scalar_scipy_dop853")
    assert tmap.metadata["schema_version"].endswith(".v3")
