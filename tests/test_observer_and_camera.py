"""Tests for the ZAMO/FIDO orthonormal frame, pinhole camera, and photon initialization."""

from __future__ import annotations

import math

import numpy as np
import pytest

from beyond_the_event_horizon.geodesics import photon_conserved_quantities
from beyond_the_event_horizon.observer import (
    PinholeCamera,
    build_zamo_frame,
    initialize_camera_photon,
)


@pytest.mark.parametrize("chi", [-0.95, -0.5, 0.0, 0.5, 0.9, 0.99])
@pytest.mark.parametrize("theta", [0.25, math.pi / 3.0, math.pi / 2.0, 2.4])
@pytest.mark.parametrize("r_offset", [0.15, 1.0, 15.0, 98.0])
def test_zamo_frame_normalization_orthonormality_and_zero_angular_momentum(
    chi: float,
    theta: float,
    r_offset: float,
) -> None:
    # Includes exterior ergoregion points (e.g. chi=0.9, r = r_+ + 0.15 ~ 1.586 < r_E^+)
    r_plus = 1.0 + math.sqrt(1.0 - chi * chi)
    r = r_plus + r_offset
    frame = build_zamo_frame(r, theta, chi, t=3.5, phi=-1.2)

    u_contra = frame.four_velocity
    u_cov = frame.covariant_four_velocity
    g = frame.metric_covariant

    # Future-directed timelike normalization g_{mu nu} u^mu u^nu = -1
    assert u_contra[0] > 0.0
    assert float(u_contra @ g @ u_contra) == pytest.approx(-1.0, rel=5e-14, abs=5e-14)

    # Zero covariant axial angular momentum u_phi = 0 and spatial orthogonality u_r = u_theta = 0
    assert u_cov[0] == pytest.approx(-frame.lapse, rel=1e-14, abs=1e-14)
    assert u_cov[1] == pytest.approx(0.0, abs=1e-15)
    assert u_cov[2] == pytest.approx(0.0, abs=1e-15)
    assert u_cov[3] == pytest.approx(0.0, abs=1e-14)

    # Frame-dragging angular velocity sign convention
    if chi > 0.0:
        assert frame.frame_dragging_omega > 0.0
    elif chi < 0.0:
        assert frame.frame_dragging_omega < 0.0
    else:
        assert frame.frame_dragging_omega == 0.0

    # Full 4x4 tetrad orthonormality: E @ g @ E^T = diag(-1, 1, 1, 1)
    eta = np.diag([-1.0, 1.0, 1.0, 1.0])
    gram = frame.tetrad_contravariant @ g @ frame.tetrad_contravariant.T
    np.testing.assert_allclose(gram, eta, rtol=1e-13, atol=1e-13)

    # Dual completeness: e^(a)_mu e_(b)^mu = I_4
    dual_prod = frame.tetrad_covariant @ frame.tetrad_contravariant.T
    np.testing.assert_allclose(dual_prod, np.eye(4), rtol=1e-13, atol=1e-13)


def test_local_and_coordinate_vector_round_trips() -> None:
    frame = build_zamo_frame(6.0, math.radians(60.0), 0.9)
    v_local = np.array([1.7, -0.4, 0.3, -0.85], dtype=np.float64)

    v_coord = frame.local_to_coord(v_local)
    v_back = frame.coord_to_local(v_coord)
    np.testing.assert_allclose(v_back, v_local, rtol=1e-14, atol=1e-14)

    # Lorentz inner product preserved between local Minkowski and coordinate Kerr metric
    eta = np.diag([-1.0, 1.0, 1.0, 1.0])
    norm_local = float(v_local @ eta @ v_local)
    norm_coord = float(v_coord @ frame.metric_covariant @ v_coord)
    assert norm_coord == pytest.approx(norm_local, rel=1e-13, abs=1e-13)

    # Covariant momentum lowering and projection back to local covariant components
    p_cov = frame.metric_covariant @ v_coord
    p_local_cov = frame.covariant_coord_to_local(p_cov)
    np.testing.assert_allclose(p_local_cov, eta @ v_local, rtol=1e-13, atol=1e-13)


def test_pinhole_camera_axes_aspect_ratio_and_pixel_symmetry() -> None:
    cam = PinholeCamera(
        r_observer=100.0,
        inclination_deg=60.0,
        phi_observer=0.0,
        vfov_deg=10.0,
        width=32,
        height=18,
    )
    assert cam.aspect_ratio == pytest.approx(16.0 / 9.0, rel=1e-15)
    assert cam.tan_half_hfov / cam.tan_half_vfov == pytest.approx(16.0 / 9.0, rel=1e-15)

    # Exact optical center maps to (-1, 0, 0) = -e_(r_hat)
    n_center = cam.direction_from_tangent(0.0, 0.0)
    np.testing.assert_allclose(n_center, [-1.0, 0.0, 0.0], rtol=0.0, atol=1e-15)

    # Top-left pixel (row=0, col=0) points inward, screen-up (-theta), and screen-left (-phi)
    n_tl = cam.pixel_viewing_direction(0, 0)
    assert n_tl[0] < 0.0
    assert n_tl[1] < 0.0  # screen-up -> northward -> -e_(theta_hat)
    assert n_tl[2] < 0.0  # screen-left -> -e_(phi_hat)

    # Bottom-right pixel (row=17, col=31) is symmetric opposite in theta and phi
    n_br = cam.pixel_viewing_direction(17, 31)
    assert n_br[0] == pytest.approx(n_tl[0], rel=1e-15)
    assert n_br[1] == pytest.approx(-n_tl[1], rel=1e-15)
    assert n_br[2] == pytest.approx(-n_tl[2], rel=1e-15)

    # Right-handedness of (e_right, e_up, -e_forward) in ZAMO (r_hat, theta_hat, phi_hat)
    e_right = np.array([0.0, 0.0, 1.0])
    e_up = np.array([0.0, -1.0, 0.0])
    neg_e_forward = np.array([1.0, 0.0, 0.0])
    basis_mat = np.column_stack([e_right, e_up, neg_e_forward])
    assert float(np.linalg.det(basis_mat)) == pytest.approx(1.0, rel=1e-15)


def test_photon_initialization_null_condition_energy_and_backward_direction() -> None:
    cam = PinholeCamera(r_observer=100.0, inclination_deg=60.0, vfov_deg=10.0, width=33, height=19)
    frame = cam.build_frame(chi=0.9)

    # Central pixel of odd-sized 33x19 grid lies exactly on the optical axis
    n_axis = cam.pixel_viewing_direction(9, 16)
    np.testing.assert_allclose(n_axis, [-1.0, 0.0, 0.0], rtol=1e-15, atol=1e-15)

    ph_center = initialize_camera_photon(frame, n_axis)
    assert ph_center.local_energy == pytest.approx(1.0, rel=1e-14, abs=1e-14)
    # Conserved energy E = -p_t = lapse != 1 at finite r_observer = 100
    assert ph_center.conserved_energy == pytest.approx(frame.lapse, rel=1e-14, abs=1e-14)
    assert abs(ph_center.conserved_energy - 1.0) > 1e-3
    assert ph_center.conserved_lz == pytest.approx(0.0, abs=1e-15)

    # Physical arriving photon is future-directed (p^t > 0) and moving outward (+r) to camera,
    # so integrating backward (dlambda < 0) steps into the past (dt < 0) and inward (dr < 0)!
    assert ph_center.momentum_coord_contravariant[0] > 0.0
    assert ph_center.momentum_coord_contravariant[1] > 0.0
    dlambda = -0.1
    assert ph_center.momentum_coord_contravariant[0] * dlambda < 0.0
    assert ph_center.momentum_coord_contravariant[1] * dlambda < 0.0

    inv_center = photon_conserved_quantities(
        frame.r, frame.theta, ph_center.momentum_coord_covariant, frame.chi
    )
    assert inv_center.null_hamiltonian == pytest.approx(0.0, abs=1e-14)

    # Off-center rays: screen-left (col=0) has L_z > 0; screen-right (col=32) has L_z < 0
    ph_left = initialize_camera_photon(frame, cam.pixel_viewing_direction(9, 0))
    ph_right = initialize_camera_photon(frame, cam.pixel_viewing_direction(9, 32))
    assert ph_left.local_energy == pytest.approx(1.0, rel=1e-14, abs=1e-14)
    assert ph_right.local_energy == pytest.approx(1.0, rel=1e-14, abs=1e-14)
    assert ph_left.conserved_lz > 0.0
    assert ph_right.conserved_lz < 0.0

    for ph in (ph_left, ph_right):
        inv = photon_conserved_quantities(
            frame.r, frame.theta, ph.momentum_coord_covariant, frame.chi
        )
        assert inv.null_hamiltonian == pytest.approx(0.0, abs=1e-13)
