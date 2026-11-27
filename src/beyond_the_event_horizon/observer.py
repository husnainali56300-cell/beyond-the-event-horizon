"""Local ZAMO/FIDO orthonormal frame, pinhole diagnostic camera, and photon initialization.

Derives the zero-angular-momentum observer (ZAMO / FIDO) frame directly from
``beyond_the_event_horizon.kerr`` on the exterior off-axis Boyer-Lindquist domain
(``r > r_+(chi)``, ``0 < theta < pi``, ``abs(chi) < 1``).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from beyond_the_event_horizon.kerr import (
    kerr_metric_covariant,
    kerr_metric_inverse,
    validate_exterior_coordinates,
)


def _require_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return value


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise ValueError(f"{name} must be a finite real number, got {value!r}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return result


@dataclass(frozen=True)
class ZAMOFrame:
    """Orthonormal local frame ``{e_(t), e_(r), e_(theta), e_(phi)}`` for a ZAMO/FIDO.

    ``tetrad_contravariant[a, mu]`` stores ``e_{(a)}^mu`` where ``a in {0,1,2,3}``
    indexes ``(t_hat, r_hat, theta_hat, phi_hat)`` and ``mu in {0,1,2,3}`` indexes
    Boyer-Lindquist coordinates ``(t, r, theta, phi)``.
    ``tetrad_covariant[a, mu]`` stores the dual one-forms ``e^{(a)}_mu`` satisfying
    ``e^{(a)}_mu e_{(b)}^mu = delta^a_b``.
    """

    t: float
    r: float
    theta: float
    phi: float
    chi: float
    lapse: float
    frame_dragging_omega: float
    metric_covariant: np.ndarray
    metric_inverse: np.ndarray
    tetrad_contravariant: np.ndarray
    tetrad_covariant: np.ndarray

    @property
    def four_velocity(self) -> np.ndarray:
        """Contravariant ZAMO 4-velocity ``u^mu = e_{(t)}^mu``."""
        return self.tetrad_contravariant[0].copy()

    @property
    def covariant_four_velocity(self) -> np.ndarray:
        """Covariant ZAMO 4-velocity ``u_mu = g_{mu nu} u^nu = (-lapse, 0, 0, 0)``."""
        return self.metric_covariant @ self.tetrad_contravariant[0]

    def local_to_coord(self, v_local: np.ndarray | list[float] | tuple[float, ...]) -> np.ndarray:
        """Transform contravariant local components ``V^(a)`` to coordinate ``V^mu``."""
        arr = np.asarray(v_local, dtype=np.float64)
        if arr.shape != (4,) or not np.all(np.isfinite(arr)):
            raise ValueError("v_local must be a finite 4-vector.")
        return self.tetrad_contravariant.T @ arr

    def coord_to_local(self, v_coord: np.ndarray | list[float] | tuple[float, ...]) -> np.ndarray:
        """Transform contravariant coordinate components ``V^mu`` to local ``V^(a)``."""
        arr = np.asarray(v_coord, dtype=np.float64)
        if arr.shape != (4,) or not np.all(np.isfinite(arr)):
            raise ValueError("v_coord must be a finite 4-vector.")
        return self.tetrad_covariant @ arr

    def covariant_coord_to_local(
        self,
        p_cov: np.ndarray | list[float] | tuple[float, ...],
    ) -> np.ndarray:
        """Transform covariant coordinate 1-form ``p_mu`` to local ``p_(a) = e_{(a)}^mu p_mu``."""
        arr = np.asarray(p_cov, dtype=np.float64)
        if arr.shape != (4,) or not np.all(np.isfinite(arr)):
            raise ValueError("p_cov must be a finite 4-vector.")
        return self.tetrad_contravariant @ arr


def build_zamo_frame(
    r: float,
    theta: float,
    chi: float,
    *,
    t: float = 0.0,
    phi: float = 0.0,
) -> ZAMOFrame:
    """Construct the exterior off-axis ZAMO/FIDO orthonormal tetrad from the Kerr metric."""
    t_val, r_val, theta_val, phi_val, spin = validate_exterior_coordinates(
        r, theta, chi, t=t, phi=phi
    )
    g_cov = kerr_metric_covariant(r_val, theta_val, spin, t=t_val, phi=phi_val)
    g_inv = kerr_metric_inverse(r_val, theta_val, spin, t=t_val, phi=phi_val)

    neg_g_tt_inv = -float(g_inv[0, 0])
    if neg_g_tt_inv <= 0.0:
        raise ValueError(f"Expected g^tt < 0 outside horizon, got g^tt={g_inv[0, 0]!r}.")

    lapse = 1.0 / math.sqrt(neg_g_tt_inv)
    omega = -float(g_cov[0, 3]) / float(g_cov[3, 3])

    sqrt_grr = math.sqrt(float(g_cov[1, 1]))
    sqrt_gthth = math.sqrt(float(g_cov[2, 2]))
    sqrt_gphph = math.sqrt(float(g_cov[3, 3]))

    e_contra = np.zeros((4, 4), dtype=np.float64)
    e_contra[0, 0] = 1.0 / lapse
    e_contra[0, 3] = omega / lapse
    e_contra[1, 1] = 1.0 / sqrt_grr
    e_contra[2, 2] = 1.0 / sqrt_gthth
    e_contra[3, 3] = 1.0 / sqrt_gphph

    e_cov = np.zeros((4, 4), dtype=np.float64)
    e_cov[0, 0] = lapse
    e_cov[1, 1] = sqrt_grr
    e_cov[2, 2] = sqrt_gthth
    e_cov[3, 0] = -omega * sqrt_gphph
    e_cov[3, 3] = sqrt_gphph

    return ZAMOFrame(
        t=t_val,
        r=r_val,
        theta=theta_val,
        phi=phi_val,
        chi=spin,
        lapse=lapse,
        frame_dragging_omega=omega,
        metric_covariant=g_cov,
        metric_inverse=g_inv,
        tetrad_contravariant=e_contra,
        tetrad_covariant=e_cov,
    )


@dataclass(frozen=True)
class PinholeCamera:
    """Diagnostic pinhole camera in a local ZAMO spatial frame.

    Conventions:
    - Image origin ``(row=0, col=0)`` is top-left; ``col`` increases screen-right
      and ``row`` increases screen-down, sampling pixel centers ``(col+0.5, row+0.5)``.
    - Optical axis (forward into the scene): ``e_forward = -e_(r_hat)`` (radially inward).
    - Screen-up: ``e_up = -e_(theta_hat)`` (northward toward the ``+z`` spin pole ``theta=0``).
    - Screen-right: ``e_right = e_forward x e_up = +e_(phi_hat)`` (increasing ``phi``).
      Thus ``(e_right, e_up, -e_forward)`` forms a right-handed orthonormal triad.
    - Square pixels: ``tan(hfov / 2) = (width / height) * tan(vfov / 2)``.
    """

    r_observer: float = 100.0
    inclination_deg: float = 60.0
    phi_observer: float = 0.0
    t_observer: float = 0.0
    vfov_deg: float = 10.0
    width: int = 32
    height: int = 18

    def __post_init__(self) -> None:
        r_obs = _require_finite_float(self.r_observer, "r_observer")
        inc_deg = _require_finite_float(self.inclination_deg, "inclination_deg")
        phi_obs = _require_finite_float(self.phi_observer, "phi_observer")
        t_obs = _require_finite_float(self.t_observer, "t_observer")
        vfov = _require_finite_float(self.vfov_deg, "vfov_deg")
        w = _require_positive_int(self.width, "width")
        h = _require_positive_int(self.height, "height")

        if r_obs <= 0.0:
            raise ValueError(f"r_observer must be positive, got {self.r_observer!r}.")
        if not (0.0 < inc_deg < 180.0):
            raise ValueError(
                f"inclination_deg must lie strictly inside (0, 180) degrees, got {self.inclination_deg!r}."
            )
        if not (0.0 < vfov < 180.0):
            raise ValueError(f"vfov_deg must lie strictly inside (0, 180) degrees, got {self.vfov_deg!r}.")

        object.__setattr__(self, "r_observer", r_obs)
        object.__setattr__(self, "inclination_deg", inc_deg)
        object.__setattr__(self, "phi_observer", phi_obs)
        object.__setattr__(self, "t_observer", t_obs)
        object.__setattr__(self, "vfov_deg", vfov)
        object.__setattr__(self, "width", w)
        object.__setattr__(self, "height", h)

    @property
    def theta_observer_rad(self) -> float:
        return math.radians(self.inclination_deg)

    @property
    def vfov_rad(self) -> float:
        return math.radians(self.vfov_deg)

    @property
    def aspect_ratio(self) -> float:
        return self.width / self.height

    @property
    def tan_half_vfov(self) -> float:
        return math.tan(0.5 * self.vfov_rad)

    @property
    def tan_half_hfov(self) -> float:
        return self.aspect_ratio * self.tan_half_vfov

    def build_frame(self, chi: float) -> ZAMOFrame:
        """Build the ZAMO frame at this camera's spacetime event for spin ``chi``."""
        return build_zamo_frame(
            self.r_observer,
            self.theta_observer_rad,
            chi,
            t=self.t_observer,
            phi=self.phi_observer,
        )

    def pixel_tangent_offsets(self, row: int, col: int) -> tuple[float, float]:
        """Return tangent-plane coordinates ``(x_cam, y_cam)`` for pixel center ``(row, col)``."""
        if isinstance(row, bool) or not isinstance(row, int) or not (0 <= row < self.height):
            raise ValueError(f"row must be an integer in [0, {self.height - 1}], got {row!r}.")
        if isinstance(col, bool) or not isinstance(col, int) or not (0 <= col < self.width):
            raise ValueError(f"col must be an integer in [0, {self.width - 1}], got {col!r}.")

        x_cam = (2.0 * (col + 0.5) / self.width - 1.0) * self.tan_half_hfov
        y_cam = (1.0 - 2.0 * (row + 0.5) / self.height) * self.tan_half_vfov
        return x_cam, y_cam

    def direction_from_tangent(self, x_cam: float, y_cam: float) -> np.ndarray:
        """Map camera tangent-plane offsets ``(x_cam, y_cam)`` to ZAMO unit viewing vector ``n``."""
        x_val = _require_finite_float(x_cam, "x_cam")
        y_val = _require_finite_float(y_cam, "y_cam")
        norm = math.sqrt(1.0 + x_val * x_val + y_val * y_val)
        # n = (-1 * e_r_hat) + (-y_cam * e_theta_hat) + (+x_cam * e_phi_hat)
        return np.array([-1.0 / norm, -y_val / norm, x_val / norm], dtype=np.float64)

    def pixel_viewing_direction(self, row: int, col: int) -> np.ndarray:
        """Return unit viewing vector ``n = (n_r, n_theta, n_phi)`` in ZAMO spatial basis."""
        x_cam, y_cam = self.pixel_tangent_offsets(row, col)
        return self.direction_from_tangent(x_cam, y_cam)

    @staticmethod
    def direction_from_sky_angles(alpha_rad: float, screen_polar_rad: float = 0.0) -> np.ndarray:
        """Return unit viewing vector ``n`` at angle ``alpha_rad`` from optical axis ``-e_(r_hat)``.

        ``screen_polar_rad = 0`` points toward screen-right (``+e_(phi_hat)``),
        ``pi / 2`` points toward screen-up (``-e_(theta_hat)``), and ``pi`` points
        toward screen-left (``-e_(phi_hat)``).
        """
        alpha = _require_finite_float(alpha_rad, "alpha_rad")
        polar = _require_finite_float(screen_polar_rad, "screen_polar_rad")
        if not (0.0 <= alpha <= math.pi):
            raise ValueError(f"alpha_rad must lie in [0, pi], got {alpha_rad!r}.")
        sin_a = math.sin(alpha)
        cos_a = math.cos(alpha)
        n_r = -cos_a
        n_theta = -sin_a * math.sin(polar)
        n_phi = sin_a * math.cos(polar)
        return np.array([n_r, n_theta, n_phi], dtype=np.float64)


@dataclass(frozen=True)
class InitialPhoton:
    """Future-directed physical photon initialized at an observer for backward ray tracing."""

    position_coord: np.ndarray
    viewing_direction_local: np.ndarray
    momentum_local_contravariant: np.ndarray
    momentum_coord_contravariant: np.ndarray
    momentum_coord_covariant: np.ndarray
    local_energy: float
    conserved_energy: float
    conserved_lz: float

    @property
    def state_vector(self) -> np.ndarray:
        """Return 8-element Hamiltonian state ``(t, r, theta, phi, p_t, p_r, p_theta, p_phi)``."""
        return np.concatenate([self.position_coord, self.momentum_coord_covariant])


def initialize_camera_photon(
    frame: ZAMOFrame,
    viewing_direction_local: np.ndarray | list[float] | tuple[float, ...],
) -> InitialPhoton:
    """Initialize a future-directed physical photon arriving from ``viewing_direction_local``.

    Follows the backward-tracing convention:
    - ``n`` is the unit spatial vector pointing from the camera into the scene.
    - The arriving physical photon moves along ``-n`` and is future-directed with
      ZAMO-measured local energy ``E_loc = -p_mu u^mu = p^(t) = 1``, so
      ``p^(a) = (1, -n_r, -n_theta, -n_phi)``.
    - Coordinate contravariant momentum is ``p^mu = e_(a)^mu p^(a)``, and canonical
      covariant momentum is ``p_mu = g_{mu nu} p^nu``.
    - Integrating toward decreasing affine parameter (``dlambda < 0``) traces the
      photon backward in coordinate time (``dt = p^t dlambda < 0``) into the scene.
    """
    n_vec = np.asarray(viewing_direction_local, dtype=np.float64)
    if n_vec.shape != (3,) or not np.all(np.isfinite(n_vec)):
        raise ValueError("viewing_direction_local must be a finite 3-vector.")

    norm = float(np.linalg.norm(n_vec))
    if not math.isclose(norm, 1.0, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(
            f"viewing_direction_local must be unit-normalized (||n||=1), got ||n||={norm:.16g}."
        )
    n_unit = n_vec / norm

    p_local = np.array([1.0, -n_unit[0], -n_unit[1], -n_unit[2]], dtype=np.float64)
    p_contra = frame.local_to_coord(p_local)
    p_cov = frame.metric_covariant @ p_contra

    pos = np.array([frame.t, frame.r, frame.theta, frame.phi], dtype=np.float64)
    local_energy = float(-(p_cov @ frame.four_velocity))

    return InitialPhoton(
        position_coord=pos,
        viewing_direction_local=n_unit,
        momentum_local_contravariant=p_local,
        momentum_coord_contravariant=p_contra,
        momentum_coord_covariant=p_cov,
        local_energy=local_energy,
        conserved_energy=float(-p_cov[0]),
        conserved_lz=float(p_cov[3]),
    )
