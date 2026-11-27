"""Tests for equatorial disk intersections, relativistic frequency shifts, and transfer caching."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad

from beyond_the_event_horizon.disk import (
    ThinDiskModel,
    kerr_equatorial_circular_orbit,
    kerr_isco_radius,
    observed_bolometric_intensity,
    observed_spectral_intensity,
    photon_frequency_shift,
)
from beyond_the_event_horizon.geodesics import (
    GeodesicSolverConfig,
    RayOutcome,
    trace_null_geodesic,
)
from beyond_the_event_horizon.observer import (
    PinholeCamera,
    build_zamo_frame,
    initialize_camera_photon,
)
from beyond_the_event_horizon.transfer import (
    DiskRayStatus,
    compute_disk_transfer_map,
    evaluate_disk_emission_on_transfer_map,
    load_disk_transfer_map,
    make_first_light_camera,
    render_grayscale_brightness_rgb,
    save_disk_transfer_map,
    trace_ray_with_thin_disk,
    validate_transfer_map_compatibility,
)


# ---------------------------------------------------------------------------
# Section 6: Equatorial Disk Intersections, Empty Hole/Outer Crossings,
#            Opaque Foreground Occlusion, and Step-Size/Tolerance Convergence
# ---------------------------------------------------------------------------
def test_disk_intersections_direct_inner_hole_indirect_and_foreground_over_shadow() -> None:
    chi = 0.9
    r_in = kerr_isco_radius(chi, 1)  # ~2.32088 r_g
    r_out = 30.0
    frame = build_zamo_frame(100.0, math.radians(60.0), chi)
    cfg = GeodesicSolverConfig(rtol=1e-10, background_radius=1000.0)

    # 1. Foreground disk in front of the vacuum black-hole shadow MUST NOT be masked out!
    #    Optical-axis ray (alpha = 0): in vacuum it plunges straight into the horizon,
    #    Wait — from theta_obs = 60 deg aimed purely radially inward (-e_r), theta stays ~60 deg
    #    and hits the horizon! Now aim slightly downward (screen_polar = -pi/2 = 1.5*pi, alpha = 0.025)
    #    so in vacuum it is inside the shadow (CAPTURED_NEAR_HORIZON), YET on the way inward it
    #    crosses theta = pi/2 at r in [r_ISCO, 30] on the foreground disk!
    n_fg = PinholeCamera.direction_from_sky_angles(0.028, 1.45 * math.pi)
    ph_fg = initialize_camera_photon(frame, n_fg)
    vac_fg = trace_null_geodesic(ph_fg, chi, cfg)
    disk_fg = trace_ray_with_thin_disk(ph_fg, chi, r_in, r_out, cfg)
    assert vac_fg.outcome == RayOutcome.CAPTURED_NEAR_HORIZON
    assert disk_fg.status == DiskRayStatus.DISK_HIT
    assert disk_fg.hit is not None
    assert r_in <= disk_fg.hit.radius <= r_out
    assert disk_fg.hit.surface_side == "north_top"
    assert disk_fg.prior_equatorial_crossings == 0

    # 2. Ray passing through the empty inner hole (r < r_in) without hitting disk -> CAPTURED
    n_hole = PinholeCamera.direction_from_sky_angles(0.008, 1.35 * math.pi)
    ph_hole = initialize_camera_photon(frame, n_hole)
    res_hole = trace_ray_with_thin_disk(ph_hole, chi, r_in, r_out, cfg)
    assert res_hole.status == DiskRayStatus.CAPTURED_NEAR_HORIZON
    assert res_hole.hit is None

    # 3. Indirect lensed underside image: ray aimed below the shadow (screen-down, polar ~ 1.52*pi,
    #    alpha ~ 0.062) passes into the southern hemisphere outside/under the hole (or crosses
    #    outside r_out / inside r_in) and bends back up to strike the SOUTH (bottom) face!
    #    Let's test with a narrower outer ring [6.0, 18.0] in Schwarzschild where geometry is transparent:
    frame_s = build_zamo_frame(100.0, math.radians(80.0), 0.0)
    # Aim below the hole (polar = -0.45*pi -> southern sky): ray crosses equator first at large r > 18
    # (empty outer crossing #1), passes under the black hole in theta > pi/2, and bends back northward
    # to hit the bottom face ("south_bottom") inside [6, 18]!
    n_under = PinholeCamera.direction_from_sky_angles(0.062, 1.52 * math.pi)
    ph_under = initialize_camera_photon(frame_s, n_under)
    res_under = trace_ray_with_thin_disk(ph_under, 0.0, 6.0, 18.0, cfg)
    assert res_under.status == DiskRayStatus.DISK_HIT
    assert res_under.hit is not None
    assert 6.0 <= res_under.hit.radius <= 18.0
    assert res_under.hit.surface_side == "south_bottom"
    assert res_under.prior_equatorial_crossings >= 1

    # 4. Opaque occlusion check: extending r_out from 18 to 80 causes that same ray's FIRST
    #    equatorial crossing (in the foreground at r > 18) to become an opaque north_top hit
    #    with 0 prior crossings, occluding the underside behind it!
    res_opaque = trace_ray_with_thin_disk(ph_under, 0.0, 6.0, 80.0, cfg)
    assert res_opaque.status == DiskRayStatus.DISK_HIT
    assert res_opaque.hit is not None
    assert res_opaque.hit.radius > 18.0
    assert res_opaque.hit.surface_side == "north_top"
    assert res_opaque.prior_equatorial_crossings == 0

    # 5. Coplanar observer guard
    frame_eq = build_zamo_frame(50.0, 0.5 * math.pi, 0.9)
    ph_eq = initialize_camera_photon(frame_eq, np.array([-1.0, 0.0, 0.0]))
    res_eq = trace_ray_with_thin_disk(ph_eq, 0.9, r_in, r_out, cfg)
    assert res_eq.status == DiskRayStatus.UNSUPPORTED_COORDINATE_BOUNDARY


def test_disk_intersection_convergence_under_max_step_and_rtol_refinement() -> None:
    chi = 0.9
    r_in = kerr_isco_radius(chi, 1)
    r_out = 30.0
    frame = build_zamo_frame(100.0, math.radians(60.0), chi)

    # Test both a direct approaching-side hit and a strongly lensed top-arch hit
    for alpha, polar in ((0.12, math.pi), (0.068, 0.42 * math.pi)):
        ph = initialize_camera_photon(
            frame, PinholeCamera.direction_from_sky_angles(alpha, polar)
        )
        ref = trace_ray_with_thin_disk(
            ph,
            chi,
            r_in,
            r_out,
            GeodesicSolverConfig(rtol=1e-12, max_step=0.5, background_radius=1000.0),
        )
        assert ref.status == DiskRayStatus.DISK_HIT and ref.hit is not None

        coarse = trace_ray_with_thin_disk(
            ph, chi, r_in, r_out, GeodesicSolverConfig(rtol=1e-7, background_radius=1000.0)
        )
        med = trace_ray_with_thin_disk(
            ph, chi, r_in, r_out, GeodesicSolverConfig(rtol=1e-10, background_radius=1000.0)
        )
        tight_step = trace_ray_with_thin_disk(
            ph,
            chi,
            r_in,
            r_out,
            GeodesicSolverConfig(rtol=1e-10, max_step=1.0, background_radius=1000.0),
        )

        for cand in (coarse, med, tight_step):
            assert cand.status == DiskRayStatus.DISK_HIT and cand.hit is not None
            assert cand.prior_equatorial_crossings == ref.prior_equatorial_crossings
            assert cand.hit.surface_side == ref.hit.surface_side

        err_coarse = abs(coarse.hit.radius - ref.hit.radius)
        err_med = abs(med.hit.radius - ref.hit.radius)
        err_step = abs(tight_step.hit.radius - ref.hit.radius)
        assert err_med < 1e-7
        assert err_step < 1e-7
        assert err_med <= err_coarse + 1e-13


# ---------------------------------------------------------------------------
# Section 8: Relativistic Frequency Shifts, Spectral/Bolometric Scaling,
#            and Spin + Orbital-Direction Mirror Reflection
# ---------------------------------------------------------------------------
def test_frequency_shift_invariance_gravitational_doppler_and_blackbody_identities() -> None:
    # 1. Momentum rescaling invariance & identical observer/emitter states -> g = 1
    frame_eq = build_zamo_frame(15.0, 0.5 * math.pi, 0.5)
    ph = initialize_camera_photon(frame_eq, np.array([-0.8, 0.2, 0.565685424949238]))
    g_same, e_o, e_e = photon_frequency_shift(
        ph.momentum_coord_covariant,
        frame_eq.four_velocity,
        ph.momentum_coord_covariant,
        frame_eq.four_velocity,
    )
    assert g_same == pytest.approx(1.0, rel=1e-15)
    assert e_o > 0.0 and e_e > 0.0

    for scale in (0.03, 7.5, 1e4):
        g_scaled, _, _ = photon_frequency_shift(
            scale * ph.momentum_coord_covariant,
            frame_eq.four_velocity,
            scale * ph.momentum_coord_covariant,
            frame_eq.four_velocity,
        )
        assert g_scaled == pytest.approx(g_same, rel=1e-15)

    # 2. Analytic Schwarzschild radial gravitational redshift between two static observers
    #    at r_emit = 8 r_g and r_obs = 100 r_g (L_z = 0 => -p_t = E_ph is constant):
    #    g_exact = sqrt((1 - 2/r_emit) / (1 - 2/r_obs))
    r_em, r_ob = 8.0, 100.0
    zamo_ob = build_zamo_frame(r_ob, math.radians(60.0), 0.0)
    zamo_em = build_zamo_frame(r_em, math.radians(60.0), 0.0)
    ph_rad = initialize_camera_photon(zamo_ob, np.array([-1.0, 0.0, 0.0]))
    res_rad = trace_null_geodesic(
        ph_rad, 0.0, GeodesicSolverConfig(rtol=1e-11, horizon_buffer=5.999999)
    )
    # Use exact conserved p_t = ph_rad.momentum_coord_covariant[0] at r_em for static ZAMO:
    p_em_static = np.array([ph_rad.momentum_coord_covariant[0], res_rad.final_state[5], 0.0, 0.0])
    g_grav, _, _ = photon_frequency_shift(
        ph_rad.momentum_coord_covariant,
        zamo_ob.four_velocity,
        p_em_static,
        zamo_em.four_velocity,
    )
    expected_grav = math.sqrt((1.0 - 2.0 / r_em) / (1.0 - 2.0 / r_ob))
    assert g_grav == pytest.approx(expected_grav, rel=1e-14)

    # 3. Independent special-relativistic longitudinal & transverse Doppler check at large r
    #    At r = 1e6 r_g (chi = 0), spacetime is nearly Minkowski; a circular orbit has speed
    #    beta = 1 / sqrt(r - 2) ~ 1e-3 and Lorentz factor gamma = 1 / sqrt(1 - beta^2).
    r_flat = 1.0e6
    zamo_flat = build_zamo_frame(r_flat, 0.5 * math.pi, 0.0)
    orb_flat = kerr_equatorial_circular_orbit(r_flat, 0.0, 1)
    # Local 3-velocity of emitter in ZAMO frame: u_local = gamma * (1, 0, 0, beta)
    u_em_local = zamo_flat.coord_to_local(orb_flat.four_velocity_contravariant)
    gamma_sr = float(u_em_local[0])
    beta_sr = float(u_em_local[3] / u_em_local[0])

    # Photon propagating along +e_phi (approaching observer): p^(a) = (1, 0, 0, +1)
    p_approaching = zamo_flat.metric_covariant @ zamo_flat.local_to_coord([1.0, 0.0, 0.0, 1.0])
    g_blue, _, _ = photon_frequency_shift(
        p_approaching, zamo_flat.four_velocity, p_approaching, orb_flat.four_velocity_contravariant
    )
    # SR formula: nu_ZAMO / nu_emit = 1 / (gamma * (1 - beta)) = sqrt((1 + beta) / (1 - beta))
    assert g_blue == pytest.approx(math.sqrt((1.0 + beta_sr) / (1.0 - beta_sr)), rel=1e-13)

    # Transverse photon (along +e_r, perpendicular to +e_phi): g = 1 / gamma
    p_transverse = zamo_flat.metric_covariant @ zamo_flat.local_to_coord([1.0, 1.0, 0.0, 0.0])
    g_trans, _, _ = photon_frequency_shift(
        p_transverse, zamo_flat.four_velocity, p_transverse, orb_flat.four_velocity_contravariant
    )
    assert g_trans == pytest.approx(1.0 / gamma_sr, rel=1e-13)

    # 4. Blackbody spectral (g^3) vs bolometric (g^4) shift consistency
    disk = ThinDiskModel(color_factor=1.3)
    r_d = 5.0
    g_shift = 1.35
    i_bol_em = disk.emitted_bolometric_intensity(r_d, use_interpolation=False)
    i_bol_obs = observed_bolometric_intensity(g_shift, i_bol_em)

    t_obs = g_shift * disk.color_temperature_k(r_d, use_interpolation=False)
    nu_scale = (1.380649e-23 * t_obs) / 6.62607015e-34
    int_obs_spec, _ = quad(
        lambda u: observed_spectral_intensity(
            g_shift,
            disk.emitted_spectral_intensity(r_d, (u * nu_scale) / g_shift, use_interpolation=False),
        )
        * nu_scale,
        0.0,
        200.0,
        epsabs=1e-12,
        epsrel=1e-11,
    )
    assert int_obs_spec == pytest.approx(i_bol_obs, rel=1e-10)


def test_joint_spin_and_orbital_reversal_mirror_symmetry_and_emergent_beaming() -> None:
    cam = make_first_light_camera(width=8, height=6, r_observer=100.0, inclination_deg=60.0)
    cfg = GeodesicSolverConfig(rtol=1e-9, background_radius=1000.0)

    disk_pos = ThinDiskModel(chi=0.9, orbital_sense=1, r_out_rg=30.0)
    disk_neg = ThinDiskModel(chi=-0.9, orbital_sense=-1, r_out_rg=30.0)

    tmap_pos = compute_disk_transfer_map(cam, 0.9, float(disk_pos.r_in_rg), 30.0, cfg)  # type: ignore[arg-type]
    tmap_neg = compute_disk_transfer_map(cam, -0.9, float(disk_neg.r_in_rg), 30.0, cfg)  # type: ignore[arg-type]

    eval_pos = evaluate_disk_emission_on_transfer_map(tmap_pos, disk_pos)
    eval_neg = evaluate_disk_emission_on_transfer_map(tmap_neg, disk_neg)

    # For +0.9 with prograde +phi orbit, approaching side is screen-left (cols 0..3),
    # so emergent Doppler beaming makes left half substantially brighter than right half!
    left_sum = float(np.nansum(eval_pos.observed_bolometric_intensity_w_m2_sr[:, :4]))
    right_sum = float(np.nansum(eval_pos.observed_bolometric_intensity_w_m2_sr[:, 4:]))
    assert left_sum > 3.0 * right_sum

    # Reversing BOTH spin (+0.9 -> -0.9) and orbital direction (+1 -> -1) reflects
    # the entire image horizontally across col <-> width - 1 - col!
    np.testing.assert_array_equal(tmap_neg.status_codes, tmap_pos.status_codes[:, ::-1])
    np.testing.assert_allclose(
        eval_neg.frequency_shift_g,
        eval_pos.frequency_shift_g[:, ::-1],
        rtol=1e-6,
        atol=1e-7,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        eval_neg.observed_bolometric_intensity_w_m2_sr,
        eval_pos.observed_bolometric_intensity_w_m2_sr[:, ::-1],
        rtol=1e-5,
        atol=1e-6,
        equal_nan=True,
    )


# ---------------------------------------------------------------------------
# Section 9: Transfer Cache Round-Trip, Emission/Exposure Reuse, and Rejection
# ---------------------------------------------------------------------------
def test_transfer_map_cache_roundtrip_reuse_and_incompatibility_rejection(
    tmp_path: Path,
) -> None:
    cam = make_first_light_camera(width=6, height=4)
    cfg = GeodesicSolverConfig(rtol=1e-9, background_radius=1000.0)
    disk_base = ThinDiskModel(
        mass_solar_masses=1e8,
        chi=0.9,
        accretion_rate_solar_masses_per_year=0.1,
        orbital_sense=1,
        r_out_rg=30.0,
    )

    tmap = compute_disk_transfer_map(cam, 0.9, float(disk_base.r_in_rg), 30.0, cfg)  # type: ignore[arg-type]
    eval_uncached = evaluate_disk_emission_on_transfer_map(tmap, disk_base)

    npz_path, json_path = save_disk_transfer_map(tmap, tmp_path / "transfer_cache.npz")
    assert npz_path.is_file() and json_path.is_file()

    loaded = load_disk_transfer_map(npz_path)
    validate_transfer_map_compatibility(loaded, disk_base, camera=cam, solver_cfg=cfg)
    eval_cached = evaluate_disk_emission_on_transfer_map(loaded, disk_base)

    # Exact bit-for-bit / machine-precision agreement between cached and uncached evaluation
    np.testing.assert_array_equal(eval_cached.status_codes, eval_uncached.status_codes)
    np.testing.assert_allclose(
        eval_cached.observed_bolometric_intensity_w_m2_sr,
        eval_uncached.observed_bolometric_intensity_w_m2_sr,
        rtol=0.0,
        atol=0.0,
        equal_nan=True,
    )

    # Emission-only change (e.g. 2x accretion rate) reuses geometry cleanly without retracing
    disk_2x_mdot = ThinDiskModel(
        mass_solar_masses=1e8,
        chi=0.9,
        accretion_rate_solar_masses_per_year=0.2,
        orbital_sense=1,
        r_out_rg=30.0,
    )
    eval_2x = evaluate_disk_emission_on_transfer_map(loaded, disk_2x_mdot)
    np.testing.assert_allclose(
        eval_2x.observed_bolometric_intensity_w_m2_sr,
        2.0 * eval_uncached.observed_bolometric_intensity_w_m2_sr,
        rtol=1e-14,
        equal_nan=True,
    )

    # Exposure-only display adjustment operates purely on evaluation arrays without retracing
    rgb_1, _ = render_grayscale_brightness_rgb(eval_cached, exposure_scale=1.0)
    rgb_2, _ = render_grayscale_brightness_rgb(eval_cached, exposure_scale=2.0)
    assert rgb_1.shape == (4, 6, 3)
    assert int(np.sum(rgb_2)) >= int(np.sum(rgb_1))

    # Reject incompatible spin, disk geometry (r_out or retrograde r_in), camera FOV, and incomplete maps
    with pytest.raises(ValueError, match="Incompatible spin"):
        evaluate_disk_emission_on_transfer_map(
            loaded, ThinDiskModel(chi=0.95, r_in_rg=float(disk_base.r_in_rg), r_out_rg=30.0)
        )
    with pytest.raises(ValueError, match="Incompatible disk outer edge"):
        evaluate_disk_emission_on_transfer_map(loaded, ThinDiskModel(chi=0.9, r_out_rg=25.0))
    with pytest.raises(ValueError, match="Incompatible disk inner edge"):
        evaluate_disk_emission_on_transfer_map(loaded, ThinDiskModel(chi=0.9, orbital_sense=-1))
    with pytest.raises(ValueError, match="camera geometry"):
        validate_transfer_map_compatibility(
            loaded, disk_base, camera=make_first_light_camera(width=6, height=4, vfov_deg=10.0)
        )

    # Incomplete timeout map must be rejected by default
    tmap_incomplete = compute_disk_transfer_map(
        cam, 0.9, float(disk_base.r_in_rg), 30.0, cfg, max_wall_seconds=0.0
    )
    inc_npz, _ = save_disk_transfer_map(tmap_incomplete, tmp_path / "incomplete.npz")
    with pytest.raises(ValueError, match="incomplete"):
        load_disk_transfer_map(inc_npz, allow_incomplete=False)
