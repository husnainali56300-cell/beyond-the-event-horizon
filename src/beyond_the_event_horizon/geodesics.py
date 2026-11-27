"""Double-precision Hamiltonian null-geodesic solver and analytical shadow checks.

State ordering:
    ``y = (t, r, theta, phi, p_t, p_r, p_theta, p_phi)``  (shape ``(8,)``, float64)

Hamiltonian equations:
    ``H(x, p) = 0.5 * g^{mu nu}(r, theta) p_mu p_nu``
    ``dx^mu / dlambda = g^{mu nu} p_nu``
    ``dp_mu / dlambda = -0.5 * (partial_mu g^{alpha beta}) p_alpha p_beta``

Backward ray tracing integrates from ``lambda = 0`` toward ``lambda = -max_affine_span < 0``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from beyond_the_event_horizon.kerr import (
    outer_horizon_radius,
    validate_exterior_coordinates,
    validate_spin,
)
from beyond_the_event_horizon.observer import InitialPhoton


class RayOutcome(str, Enum):
    """Distinct terminal classifications for backward-traced rays."""

    CAPTURED_NEAR_HORIZON = "captured_near_horizon"
    ESCAPED_BACKGROUND = "escaped_background"
    UNSUPPORTED_COORDINATE_BOUNDARY = "unsupported_coordinate_boundary"
    BUDGET_EXHAUSTED = "budget_exhausted"
    INTEGRATION_FAILURE = "integration_failure"
    UNCOMPUTED = "uncomputed"


class _RhsBudgetExceeded(Exception):
    """Internal control-flow signal when RHS call count hits max_rhs_evaluations."""


@dataclass(frozen=True)
class ConservedQuantities:
    """Conserved quantities along a Kerr null geodesic in normalized Boyer-Lindquist units."""

    energy: float
    axial_angular_momentum: float
    null_hamiltonian: float
    carter_constant: float


@dataclass(frozen=True)
class GeodesicSolverConfig:
    """Configuration and termination thresholds for ``trace_null_geodesic``."""

    rtol: float = 1e-10
    atol: tuple[float, float, float, float, float, float, float, float] | None = None
    horizon_buffer: float = 1e-2
    background_radius: float = 1000.0
    axis_buffer: float = 1e-5
    max_affine_span: float = 5000.0
    max_rhs_evaluations: int = 50_000
    max_step: float = math.inf

    def __post_init__(self) -> None:
        if isinstance(self.rtol, bool) or not math.isfinite(self.rtol) or self.rtol <= 0.0:
            raise ValueError(f"rtol must be a finite positive float, got {self.rtol!r}.")
        if (
            isinstance(self.horizon_buffer, bool)
            or not math.isfinite(self.horizon_buffer)
            or self.horizon_buffer <= 0.0
        ):
            raise ValueError(
                f"horizon_buffer must be strictly positive, got {self.horizon_buffer!r}."
            )
        if (
            isinstance(self.background_radius, bool)
            or not math.isfinite(self.background_radius)
            or self.background_radius <= 0.0
        ):
            raise ValueError(
                f"background_radius must be strictly positive, got {self.background_radius!r}."
            )
        if (
            isinstance(self.axis_buffer, bool)
            or not math.isfinite(self.axis_buffer)
            or not (0.0 < self.axis_buffer < 0.25 * math.pi)
        ):
            raise ValueError(
                f"axis_buffer must lie in (0, pi/4) radians, got {self.axis_buffer!r}."
            )
        if (
            isinstance(self.max_affine_span, bool)
            or not math.isfinite(self.max_affine_span)
            or self.max_affine_span <= 0.0
        ):
            raise ValueError(
                f"max_affine_span must be strictly positive, got {self.max_affine_span!r}."
            )
        if (
            isinstance(self.max_rhs_evaluations, bool)
            or not isinstance(self.max_rhs_evaluations, int)
            or self.max_rhs_evaluations <= 0
        ):
            raise ValueError(
                f"max_rhs_evaluations must be a positive integer, got {self.max_rhs_evaluations!r}."
            )
        if isinstance(self.max_step, bool) or self.max_step <= 0.0 or math.isnan(self.max_step):
            raise ValueError(f"max_step must be positive (or inf), got {self.max_step!r}.")

        if self.atol is not None:
            if len(self.atol) != 8 or any(
                isinstance(v, bool) or not math.isfinite(v) or v <= 0.0 for v in self.atol
            ):
                raise ValueError("atol must be None or an 8-tuple of finite positive floats.")

    def resolved_atol(self) -> np.ndarray:
        """Return component-aware 8-element absolute tolerance vector.

        Scales ``(t, r)`` tolerances with ``rtol`` and angular/momentum components
        ``(theta, phi, p_t, p_r, p_theta, p_phi)`` 100x tighter so turning points
        (``p_r = 0``, ``p_theta = 0``) maintain accuracy without stalling steps.
        """
        if self.atol is not None:
            return np.asarray(self.atol, dtype=np.float64)
        base = max(self.rtol, 1e-14)
        ang_mom = max(0.01 * self.rtol, 1e-15)
        return np.array(
            [base, base, ang_mom, ang_mom, ang_mom, ang_mom, ang_mom, ang_mom],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class RayResult:
    """Complete outcome and numerical diagnostics for a single traced photon ray.

    Notes on diagnostic definitions:
    - ``min_radius`` and ``max_radius`` are sampled extrema across the solver's
      accepted integration knots ``sol.y[1, :]``, NOT root-localized turning points.
    - ``turning_point_radius`` is localized via root-finding on ``p_r(lambda) = 0``
      (inward-to-outward radial bounce during backward integration) when such a
      turning point occurs along the integrated path; otherwise ``None``.
    - ``max_abs_hamiltonian_error``, ``max_normalized_hamiltonian_error``, and
      ``max_scaled_carter_error`` are sampled maxima across accepted solver knots.
    """

    outcome: RayOutcome
    reason: str
    final_affine_parameter: float
    final_state: np.ndarray
    min_radius: float
    max_radius: float
    rhs_evaluations: int
    initial_invariants: ConservedQuantities
    final_invariants: ConservedQuantities
    max_abs_hamiltonian_error: float
    max_normalized_hamiltonian_error: float
    max_scaled_carter_error: float
    turning_point_radius: float | None = None
    affine_history: np.ndarray | None = None
    state_history: np.ndarray | None = None


def _inverse_and_partials_scalar(
    r_val: float,
    theta_val: float,
    spin: float,
    _trig: Any = math,
) -> tuple[
    tuple[float, float, float, float, float],
    tuple[float, float, float, float, float],
    tuple[float, float, float, float, float],
]:
    """Compute ``(tt, tphi, rr, thth, phph)`` for ``g^{ab}``, ``d_r g^{ab}``, ``d_theta g^{ab}``.

    ``_trig=numpy`` evaluates the identical expressions element-wise on arrays
    (used by the batched engine); the default ``math`` keeps the scalar reference path.
    """
    sin_t = _trig.sin(theta_val)
    cos_t = _trig.cos(theta_val)
    sin2 = sin_t * sin_t
    cos2 = cos_t * cos_t
    sin_cos = sin_t * cos_t
    chi2 = spin * spin
    r2 = r_val * r_val

    sigma = r2 + chi2 * cos2
    delta = r2 - 2.0 * r_val + chi2
    sigma2 = sigma * sigma
    delta2 = delta * delta
    sigma_delta = sigma * delta
    r2_plus_chi2 = r2 + chi2

    # Inverse metric entries (cancellation-free partial-fraction forms)
    g_tt = -(r2_plus_chi2 / delta) - (2.0 * r_val * chi2 * sin2) / sigma_delta
    g_tphi = -(2.0 * r_val * spin) / sigma_delta
    g_rr = delta / sigma
    g_thth = 1.0 / sigma
    g_phph = 1.0 / (sigma * sin2) - chi2 / sigma_delta

    # Radial derivatives d/dr g^{alpha beta}
    p_r = 2.0 * r_val * delta + 2.0 * (r_val - 1.0) * sigma
    num_r_over_p = sigma_delta - r_val * p_r  # d/dr (r / (Sigma Delta)) numerator
    denom_p2 = sigma2 * delta2

    dg_tt_dr = (2.0 * (r2 - chi2)) / delta2 - (2.0 * chi2 * sin2 * num_r_over_p) / denom_p2
    dg_tphi_dr = -(2.0 * spin * num_r_over_p) / denom_p2
    dg_rr_dr = (2.0 * (r2 - chi2 * cos2 - r_val * chi2 * sin2)) / sigma2
    dg_thth_dr = -(2.0 * r_val) / sigma2
    dg_phph_dr = -(2.0 * r_val) / (sigma2 * sin2) + (chi2 * p_r) / denom_p2

    # Polar derivatives d/dtheta g^{alpha beta}
    sigma2_delta = sigma2 * delta
    dg_tt_dth = -(4.0 * r_val * chi2 * r2_plus_chi2 * sin_cos) / sigma2_delta
    dg_tphi_dth = -(4.0 * r_val * (spin * chi2) * sin_cos) / sigma2_delta
    dg_rr_dth = (2.0 * chi2 * delta * sin_cos) / sigma2
    dg_thth_dth = (2.0 * chi2 * sin_cos) / sigma2
    dg_phph_dth = -(2.0 * cos_t * (sigma - chi2 * sin2)) / (sigma2 * (sin2 * sin_t)) - (
        2.0 * (chi2 * chi2) * sin_cos
    ) / sigma2_delta

    return (
        (g_tt, g_tphi, g_rr, g_thth, g_phph),
        (dg_tt_dr, dg_tphi_dr, dg_rr_dr, dg_thth_dr, dg_phph_dr),
        (dg_tt_dth, dg_tphi_dth, dg_rr_dth, dg_thth_dth, dg_phph_dth),
    )


def kerr_inverse_metric_derivatives(
    r: float,
    theta: float,
    chi: float,
) -> np.ndarray:
    """Return analytic partial derivatives ``dg_inv[mu, alpha, beta] = d_mu g^{alpha beta}``.

    Shape is ``(4, 4, 4)`` in ``(t, r, theta, phi)`` coordinate order; slices ``mu=0`` (t)
    and ``mu=3`` (phi) vanish identically by stationarity and axisymmetry.
    """
    _, r_val, theta_val, _, spin = validate_exterior_coordinates(r, theta, chi)
    _, dr_vals, dth_vals = _inverse_and_partials_scalar(r_val, theta_val, spin)

    dg = np.zeros((4, 4, 4), dtype=np.float64)
    for mu_idx, vals in ((1, dr_vals), (2, dth_vals)):
        tt, tphi, rr, thth, phph = vals
        dg[mu_idx, 0, 0] = tt
        dg[mu_idx, 0, 3] = tphi
        dg[mu_idx, 3, 0] = tphi
        dg[mu_idx, 1, 1] = rr
        dg[mu_idx, 2, 2] = thth
        dg[mu_idx, 3, 3] = phph
    return dg


def hamiltonian_rhs(
    state: np.ndarray | list[float] | tuple[float, ...],
    chi: float,
) -> np.ndarray:
    """Evaluate the 8-element Hamiltonian geodesic RHS on the valid exterior off-axis domain."""
    arr = np.asarray(state, dtype=np.float64)
    if arr.shape != (8,):
        raise ValueError(f"state must have shape (8,), got {arr.shape}.")
    t_val, r_val, theta_val, phi_val, spin = validate_exterior_coordinates(
        arr[1], arr[2], chi, t=arr[0], phi=arr[3]
    )
    if not np.all(np.isfinite(arr[4:])):
        raise ValueError("Covariant momentum components must be finite.")

    p_t, p_r, p_th, p_ph = float(arr[4]), float(arr[5]), float(arr[6]), float(arr[7])
    g_vals, dr_vals, dth_vals = _inverse_and_partials_scalar(r_val, theta_val, spin)
    g_tt, g_tphi, g_rr, g_thth, g_phph = g_vals
    dg_tt_dr, dg_tphi_dr, dg_rr_dr, dg_thth_dr, dg_phph_dr = dr_vals
    dg_tt_dth, dg_tphi_dth, dg_rr_dth, dg_thth_dth, dg_phph_dth = dth_vals

    dt = g_tt * p_t + g_tphi * p_ph
    dr = g_rr * p_r
    dth = g_thth * p_th
    dph = g_tphi * p_t + g_phph * p_ph

    pt2 = p_t * p_t
    two_pt_pph = 2.0 * p_t * p_ph
    pr2 = p_r * p_r
    pth2 = p_th * p_th
    pph2 = p_ph * p_ph

    dpr = -0.5 * (
        dg_tt_dr * pt2
        + dg_tphi_dr * two_pt_pph
        + dg_rr_dr * pr2
        + dg_thth_dr * pth2
        + dg_phph_dr * pph2
    )
    dpth = -0.5 * (
        dg_tt_dth * pt2
        + dg_tphi_dth * two_pt_pph
        + dg_rr_dth * pr2
        + dg_thth_dth * pth2
        + dg_phph_dth * pph2
    )

    return np.array([dt, dr, dth, dph, 0.0, dpr, dpth, 0.0], dtype=np.float64)


def photon_conserved_quantities(
    r: float,
    theta: float,
    p_cov: np.ndarray | list[float] | tuple[float, ...],
    chi: float,
) -> ConservedQuantities:
    """Compute ``(E, L_z, H, Q)`` for covariant photon momentum ``p_cov`` at ``(r, theta)``."""
    _, r_val, theta_val, _, spin = validate_exterior_coordinates(r, theta, chi)
    p = np.asarray(p_cov, dtype=np.float64)
    if p.shape != (4,) or not np.all(np.isfinite(p)):
        raise ValueError("p_cov must be a finite 4-vector.")

    p_t, p_r, p_th, p_ph = float(p[0]), float(p[1]), float(p[2]), float(p[3])
    g_vals, _, _ = _inverse_and_partials_scalar(r_val, theta_val, spin)
    g_tt, g_tphi, g_rr, g_thth, g_phph = g_vals

    h_val = 0.5 * (
        g_tt * p_t * p_t
        + 2.0 * g_tphi * p_t * p_ph
        + g_rr * p_r * p_r
        + g_thth * p_th * p_th
        + g_phph * p_ph * p_ph
    )

    energy = -p_t
    lz = p_ph
    sin_t = math.sin(theta_val)
    cos_t = math.cos(theta_val)
    carter_q = p_th * p_th + (cos_t * cos_t) * (
        (lz * lz) / (sin_t * sin_t) - (spin * spin) * (energy * energy)
    )

    return ConservedQuantities(
        energy=energy,
        axial_angular_momentum=lz,
        null_hamiltonian=h_val,
        carter_constant=carter_q,
    )


def _hamiltonian_and_scale(
    r_val: float,
    theta_val: float,
    p_cov: np.ndarray,
    spin: float,
) -> tuple[float, float]:
    """Return ``(H, scale)`` where ``scale`` is the floored 1-norm of Hamiltonian terms.

    Exact definition:
        ``H = t_tt + t_tph + t_rr + t_thth + t_phph``
        ``scale = max(1.0, |t_tt| + |t_tph| + |t_rr| + |t_thth| + |t_phph|)``
    with ``t_tt = 0.5 g^{tt} p_t^2``, ``t_tph = g^{tphi} p_t p_phi``,
    ``t_rr = 0.5 g^{rr} p_r^2``, ``t_thth = 0.5 g^{thth} p_theta^2``, and
    ``t_phph = 0.5 g^{phph} p_phi^2``.
    """
    p_t, p_r, p_th, p_ph = float(p_cov[0]), float(p_cov[1]), float(p_cov[2]), float(p_cov[3])
    g_vals, _, _ = _inverse_and_partials_scalar(r_val, theta_val, spin)
    g_tt, g_tphi, g_rr, g_thth, g_phph = g_vals
    t_tt = 0.5 * g_tt * p_t * p_t
    t_tph = g_tphi * p_t * p_ph
    t_rr = 0.5 * g_rr * p_r * p_r
    t_thth = 0.5 * g_thth * p_th * p_th
    t_phph = 0.5 * g_phph * p_ph * p_ph
    h_val = t_tt + t_tph + t_rr + t_thth + t_phph
    scale = max(1.0, abs(t_tt) + abs(t_tph) + abs(t_rr) + abs(t_thth) + abs(t_phph))
    return h_val, scale


def normalized_hamiltonian_error(
    r: float,
    theta: float,
    p_cov: np.ndarray | list[float] | tuple[float, ...],
    chi: float,
) -> float:
    """Return ``|H| / max(1.0, sum_k |H_term_k|)`` on the exterior off-axis domain."""
    _, r_val, theta_val, _, spin = validate_exterior_coordinates(r, theta, chi)
    p = np.asarray(p_cov, dtype=np.float64)
    if p.shape != (4,) or not np.all(np.isfinite(p)):
        raise ValueError("p_cov must be a finite 4-vector.")
    h_val, scale = _hamiltonian_and_scale(r_val, theta_val, p, spin)
    return abs(h_val) / scale


def scaled_carter_drift(q_current: float, q_initial: float, energy: float) -> float:
    """Return ``|Q - Q_0| / max(1.0, |Q_0|, E^2)``, avoiding division by zero when ``Q_0 = 0``."""
    denom = max(1.0, abs(q_initial), energy * energy)
    return abs(q_current - q_initial) / denom


def trace_null_geodesic(
    photon: InitialPhoton,
    chi: float,
    config: GeodesicSolverConfig | None = None,
    *,
    save_history: bool = False,
) -> RayResult:
    """Integrate a photon trajectory backward in affine parameter using SciPy DOP853."""
    spin = validate_spin(chi)
    cfg = config if config is not None else GeodesicSolverConfig()
    y0 = photon.state_vector
    _, r0, theta0, _, _ = validate_exterior_coordinates(
        y0[1], y0[2], spin, t=y0[0], phi=y0[3]
    )

    r_plus = outer_horizon_radius(spin)
    r_capture = r_plus + cfg.horizon_buffer
    r_bg = cfg.background_radius
    if r0 <= r_capture:
        raise ValueError(
            f"Observer radius r={r0!r} must exceed capture radius r_capture={r_capture:.16g}."
        )
    if r0 >= r_bg:
        raise ValueError(
            f"background_radius={r_bg!r} must exceed observer radius r={r0!r}."
        )
    if not (cfg.axis_buffer < theta0 < math.pi - cfg.axis_buffer):
        raise ValueError(
            f"Observer polar angle theta={theta0!r} lies inside axis_buffer={cfg.axis_buffer!r}."
        )

    init_inv = photon_conserved_quantities(r0, theta0, y0[4:], spin)
    atol_vec = cfg.resolved_atol()
    rhs_calls = 0

    def _safe_rhs(_lam: float, y: np.ndarray) -> np.ndarray:
        nonlocal rhs_calls
        rhs_calls += 1
        if rhs_calls > cfg.max_rhs_evaluations:
            raise _RhsBudgetExceeded(
                f"Exceeded max_rhs_evaluations={cfg.max_rhs_evaluations}."
            )

        r_cur = float(y[1])
        th_cur = float(y[2])
        if not (math.isfinite(r_cur) and math.isfinite(th_cur)):
            return np.full(8, np.nan, dtype=np.float64)

        # Reject intermediate RK trial stages that overshoot into r <= r_+ or poles
        # without clamping singular denominators; DOP853 shrinks h_abs by MIN_FACTOR.
        if r_cur <= r_plus or th_cur <= 0.0 or th_cur >= math.pi:
            return np.full(8, np.nan, dtype=np.float64)
        delta_cur = r_cur * r_cur - 2.0 * r_cur + spin * spin
        sin_cur = math.sin(th_cur)
        if delta_cur <= 0.0 or sin_cur <= 0.0:
            return np.full(8, np.nan, dtype=np.float64)

        p_t, p_r, p_th, p_ph = float(y[4]), float(y[5]), float(y[6]), float(y[7])
        g_vals, dr_vals, dth_vals = _inverse_and_partials_scalar(r_cur, th_cur, spin)
        g_tt, g_tphi, g_rr, g_thth, g_phph = g_vals
        dg_tt_dr, dg_tphi_dr, dg_rr_dr, dg_thth_dr, dg_phph_dr = dr_vals
        dg_tt_dth, dg_tphi_dth, dg_rr_dth, dg_thth_dth, dg_phph_dth = dth_vals

        dt = g_tt * p_t + g_tphi * p_ph
        dr = g_rr * p_r
        dth = g_thth * p_th
        dph = g_tphi * p_t + g_phph * p_ph

        pt2 = p_t * p_t
        two_pt_pph = 2.0 * p_t * p_ph
        pr2 = p_r * p_r
        pth2 = p_th * p_th
        pph2 = p_ph * p_ph

        dpr = -0.5 * (
            dg_tt_dr * pt2
            + dg_tphi_dr * two_pt_pph
            + dg_rr_dr * pr2
            + dg_thth_dr * pth2
            + dg_phph_dr * pph2
        )
        dpth = -0.5 * (
            dg_tt_dth * pt2
            + dg_tphi_dth * two_pt_pph
            + dg_rr_dth * pr2
            + dg_thth_dth * pth2
            + dg_phph_dth * pph2
        )
        return np.array([dt, dr, dth, dph, 0.0, dpr, dpth, 0.0], dtype=np.float64)

    def _horizon_event(_lam: float, y: np.ndarray) -> float:
        return float(y[1]) - r_capture

    _horizon_event.terminal = True  # type: ignore[attr-defined]
    _horizon_event.direction = -1.0  # type: ignore[attr-defined]

    def _background_event(_lam: float, y: np.ndarray) -> float:
        return float(y[1]) - r_bg

    _background_event.terminal = True  # type: ignore[attr-defined]
    _background_event.direction = 1.0  # type: ignore[attr-defined]

    def _axis_event(_lam: float, y: np.ndarray) -> float:
        th = float(y[2])
        return min(th - cfg.axis_buffer, (math.pi - cfg.axis_buffer) - th)

    _axis_event.terminal = True  # type: ignore[attr-defined]
    _axis_event.direction = -1.0  # type: ignore[attr-defined]

    def _radial_turning_event(_lam: float, y: np.ndarray) -> float:
        # Along backward integration (dlambda < 0), dr/d(-lambda) = -g^{rr} p_r.
        # A radial periapsis bounce transitions from inward (p_r > 0) to outward (p_r < 0),
        # so y[5] = p_r crosses zero from positive to negative (direction = -1.0).
        return float(y[5])

    _radial_turning_event.terminal = False  # type: ignore[attr-defined]
    _radial_turning_event.direction = -1.0  # type: ignore[attr-defined]

    try:
        sol = solve_ivp(
            _safe_rhs,
            t_span=(0.0, -cfg.max_affine_span),
            y0=y0,
            method="DOP853",
            rtol=cfg.rtol,
            atol=atol_vec,
            max_step=cfg.max_step,
            events=[_horizon_event, _background_event, _axis_event, _radial_turning_event],
        )
    except _RhsBudgetExceeded as exc:
        h0, s0 = _hamiltonian_and_scale(r0, theta0, y0[4:], spin)
        return RayResult(
            outcome=RayOutcome.BUDGET_EXHAUSTED,
            reason=str(exc),
            final_affine_parameter=0.0,
            final_state=y0.copy(),
            min_radius=r0,
            max_radius=r0,
            rhs_evaluations=rhs_calls,
            initial_invariants=init_inv,
            final_invariants=init_inv,
            max_abs_hamiltonian_error=abs(h0),
            max_normalized_hamiltonian_error=abs(h0) / s0,
            max_scaled_carter_error=0.0,
            affine_history=np.array([0.0], dtype=np.float64) if save_history else None,
            state_history=y0.reshape(8, 1).copy() if save_history else None,
        )
    except Exception as exc:  # pragma: no cover - defensive guard
        h0, s0 = _hamiltonian_and_scale(r0, theta0, y0[4:], spin)
        return RayResult(
            outcome=RayOutcome.INTEGRATION_FAILURE,
            reason=f"Unhandled solver exception: {type(exc).__name__}: {exc}",
            final_affine_parameter=0.0,
            final_state=y0.copy(),
            min_radius=r0,
            max_radius=r0,
            rhs_evaluations=rhs_calls,
            initial_invariants=init_inv,
            final_invariants=init_inv,
            max_abs_hamiltonian_error=abs(h0),
            max_normalized_hamiltonian_error=abs(h0) / s0,
            max_scaled_carter_error=0.0,
            affine_history=None,
            state_history=None,
        )

    y_hist = sol.y
    t_hist = sol.t
    final_y = y_hist[:, -1].copy()
    final_lam = float(t_hist[-1])
    min_r = float(np.min(y_hist[1, :]))
    max_r = float(np.max(y_hist[1, :]))

    # Evaluate invariants across accepted solver knots
    h0, s0 = _hamiltonian_and_scale(r0, theta0, y0[4:], spin)
    max_h_err = abs(h0)
    max_h_norm_err = abs(h0) / s0
    max_q_err = 0.0
    final_inv = init_inv
    for idx in range(y_hist.shape[1]):
        yk = y_hist[:, idx]
        if yk[1] > r_plus and 0.0 < yk[2] < math.pi:
            inv_k = photon_conserved_quantities(float(yk[1]), float(yk[2]), yk[4:], spin)
            hk, sk = _hamiltonian_and_scale(float(yk[1]), float(yk[2]), yk[4:], spin)
            max_h_err = max(max_h_err, abs(hk))
            max_h_norm_err = max(max_h_norm_err, abs(hk) / sk)
            max_q_err = max(
                max_q_err,
                scaled_carter_drift(
                    inv_k.carter_constant,
                    init_inv.carter_constant,
                    init_inv.energy,
                ),
            )
            if idx == y_hist.shape[1] - 1:
                final_inv = inv_k

    if sol.status == 1:
        if len(sol.t_events[0]) > 0:
            outcome = RayOutcome.CAPTURED_NEAR_HORIZON
            reason = f"Crossed near-horizon buffer r_capture={r_capture:.8f} inward."
        elif len(sol.t_events[1]) > 0:
            outcome = RayOutcome.ESCAPED_BACKGROUND
            reason = f"Crossed background sphere r_background={r_bg:.2f} outward."
        elif len(sol.t_events[2]) > 0:
            outcome = RayOutcome.UNSUPPORTED_COORDINATE_BOUNDARY
            reason = f"Approached polar coordinate axis within axis_buffer={cfg.axis_buffer:.2e} rad."
        else:  # pragma: no cover
            outcome = RayOutcome.INTEGRATION_FAILURE
            reason = "Solver reported terminal event without matching event record."
    elif sol.status == 0:
        outcome = RayOutcome.BUDGET_EXHAUSTED
        reason = (
            f"Reached max_affine_span={cfg.max_affine_span:.2f} without crossing "
            "capture or background boundaries."
        )
    else:
        near_pole = final_y[2] <= 2.0 * cfg.axis_buffer or final_y[2] >= math.pi - 2.0 * cfg.axis_buffer
        near_hor = final_y[1] <= r_capture + cfg.horizon_buffer
        if near_pole or near_hor:
            outcome = RayOutcome.UNSUPPORTED_COORDINATE_BOUNDARY
            reason = f"Step size collapsed near coordinate boundary: {sol.message}"
        else:
            outcome = RayOutcome.INTEGRATION_FAILURE
            reason = f"DOP853 integration failed (status={sol.status}): {sol.message}"

    turning_r: float | None = None
    if sol.y_events is not None and len(sol.y_events) > 3 and len(sol.y_events[3]) > 0:
        turning_r = float(np.min(sol.y_events[3][:, 1]))

    return RayResult(
        outcome=outcome,
        reason=reason,
        final_affine_parameter=final_lam,
        final_state=final_y,
        min_radius=min_r,
        max_radius=max_r,
        rhs_evaluations=int(sol.nfev),
        initial_invariants=init_inv,
        final_invariants=final_inv,
        max_abs_hamiltonian_error=max_h_err,
        max_normalized_hamiltonian_error=max_h_norm_err,
        max_scaled_carter_error=max_q_err,
        turning_point_radius=turning_r,
        affine_history=t_hist.copy() if save_history else None,
        state_history=y_hist.copy() if save_history else None,
    )


# ---------------------------------------------------------------------------
# Independent Analytical Shadow & Separated Radial-Potential Reference Checks
# ---------------------------------------------------------------------------
def schwarzschild_shadow_angular_radius(r_observer: float) -> float:
    """Return exact Synge (1966) / Perlick & Tsupko Eq. (7) shadow angular radius (radians).

    Valid for a static observer at normalized ``r_observer > 2`` in Schwarzschild
    spacetime (``chi = 0``), where ``r_ph = 3`` and ``b_cr = 3 * sqrt(3)``.
    """
    if isinstance(r_observer, bool) or not math.isfinite(r_observer) or r_observer <= 2.0:
        raise ValueError(
            f"Static Schwarzschild observer requires finite r_observer > 2, got {r_observer!r}."
        )
    sin_alpha = (3.0 * math.sqrt(3.0) * math.sqrt(1.0 - 2.0 / r_observer)) / r_observer
    sin_alpha = min(1.0, max(0.0, sin_alpha))
    base_angle = math.asin(sin_alpha)
    if r_observer < 3.0:
        return math.pi - base_angle
    return base_angle


@dataclass(frozen=True)
class RadialPotentialPrediction:
    """Independent Kerr capture/escape prediction from the separated quartic ``R(r)``."""

    predicted_outcome: RayOutcome
    b_impact: float
    q_carter: float
    turning_point_radius: float | None


def kerr_radial_potential_predict(
    photon: InitialPhoton,
    chi: float,
    *,
    root_imag_tol: float = 1e-9,
) -> RadialPotentialPrediction:
    """Classify capture vs escape independently via roots of Carter's radial quartic ``R(r)``.

    Uses ``R(r) = r^4 + (chi^2 - b^2 - q) r^2 + 2[(b - chi)^2 + q] r - chi^2 q``
    without invoking ``trace_null_geodesic`` or ``solve_ivp``.
    """
    spin = validate_spin(chi)
    r_obs = float(photon.position_coord[1])
    theta_obs = float(photon.position_coord[2])
    p_cov = photon.momentum_coord_covariant
    inv = photon_conserved_quantities(r_obs, theta_obs, p_cov, spin)

    energy = inv.energy
    if energy <= 0.0:
        raise ValueError(f"Expected positive Killing energy E > 0, got E={energy!r}.")

    b = inv.axial_angular_momentum / energy
    q = inv.carter_constant / (energy * energy)
    r_plus = outer_horizon_radius(spin)

    # Initial backward radial direction: dr/d(-lambda) = -g^{rr} p_r.
    # If p_r < 0, backward motion immediately heads outward (dr/d(-lambda) > 0).
    p_r = float(p_cov[1])
    coeffs = np.array(
        [
            1.0,
            0.0,
            spin * spin - b * b - q,
            2.0 * ((b - spin) * (b - spin) + q),
            -(spin * spin) * q,
        ],
        dtype=np.float64,
    )
    roots = np.roots(coeffs)
    real_roots = sorted(
        float(rt.real) for rt in roots if abs(float(rt.imag)) <= root_imag_tol
    )

    if p_r < 0.0:
        upper_roots = [rt for rt in real_roots if rt > r_obs + 1e-9]
        if not upper_roots:
            return RadialPotentialPrediction(
                predicted_outcome=RayOutcome.ESCAPED_BACKGROUND,
                b_impact=b,
                q_carter=q,
                turning_point_radius=None,
            )

    # Backward ray starts moving inward (p_r >= 0): check for a turning point in (r_+, r_obs].
    candidates = [rt for rt in real_roots if (r_plus + 1e-8) < rt <= (r_obs + 1e-7)]
    for r_turn in reversed(candidates):
        # Verify R(r) actually becomes negative just inside r_turn (genuine barrier, not double root)
        r_probe = max(0.5 * (r_plus + r_turn), r_turn - 1e-4)
        val_probe = float(np.polyval(coeffs, r_probe))
        if val_probe < 0.0:
            return RadialPotentialPrediction(
                predicted_outcome=RayOutcome.ESCAPED_BACKGROUND,
                b_impact=b,
                q_carter=q,
                turning_point_radius=min(r_turn, r_obs),
            )

    return RadialPotentialPrediction(
        predicted_outcome=RayOutcome.CAPTURED_NEAR_HORIZON,
        b_impact=b,
        q_carter=q,
        turning_point_radius=None,
    )
