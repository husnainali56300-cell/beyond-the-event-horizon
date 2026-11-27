"""Cache invalidation, optimized-vs-reference agreement, sampling convergence, and radiance stability."""

from __future__ import annotations

import copy
import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest

from beyond_the_event_horizon.batch import compute_disk_transfer_map_batched, trace_photons_batched
from beyond_the_event_horizon.disk import ThinDiskModel
from beyond_the_event_horizon.geodesics import GeodesicSolverConfig
from beyond_the_event_horizon.observer import PinholeCamera, build_zamo_frame, initialize_camera_photon
from beyond_the_event_horizon.sampling import (
    adaptive_refinement_mask,
    box_downsample,
    supersampled_camera,
)
from beyond_the_event_horizon.transfer import (
    DISK_STATUS_TO_CODE,
    DiskRayStatus,
    DiskTransferMap,
    compute_disk_transfer_map,
    evaluate_disk_emission_on_transfer_map,
    geometry_code_fingerprint,
    load_disk_transfer_map,
    make_first_light_camera,
    save_disk_transfer_map,
    trace_ray_with_thin_disk,
    validate_transfer_map_compatibility,
)

CHI = 0.9
R_OUT = 30.0
CFG = GeodesicSolverConfig(rtol=1e-10, background_radius=1000.0)
DISK = ThinDiskModel(chi=CHI, r_out_rg=R_OUT)
R_IN = float(DISK.r_in_rg)  # type: ignore[arg-type]
HIT = DISK_STATUS_TO_CODE[DiskRayStatus.DISK_HIT]


@pytest.fixture(scope="module")
def small_map() -> tuple[PinholeCamera, DiskTransferMap]:
    cam = make_first_light_camera(width=3, height=2)
    return cam, compute_disk_transfer_map(cam, CHI, R_IN, R_OUT, CFG)


# ---------------------------------------------------------------------------
# Cache invalidation: every geometry-relevant setting must reject stale maps
# ---------------------------------------------------------------------------
def test_matching_configuration_is_accepted(small_map: tuple[PinholeCamera, DiskTransferMap]) -> None:
    cam, tmap = small_map
    validate_transfer_map_compatibility(tmap, DISK, camera=cam, solver_cfg=CFG)
    assert tmap.metadata["code_fingerprint_sha256"] == geometry_code_fingerprint()


@pytest.mark.parametrize(
    "camera_change",
    [
        {"r_observer": 99.0},
        {"inclination_deg": 59.0},
        {"phi_observer": 0.1},
        {"t_observer": 5.0},
        {"vfov_deg": 20.0},
        {"width": 6},
        {"height": 4},
    ],
)
def test_camera_position_view_and_resolution_changes_are_rejected(
    small_map: tuple[PinholeCamera, DiskTransferMap], camera_change: dict[str, float]
) -> None:
    cam, tmap = small_map
    other = dataclasses.replace(cam, **camera_change)
    with pytest.raises(ValueError, match="camera geometry"):
        validate_transfer_map_compatibility(tmap, DISK, camera=other, solver_cfg=CFG)
    # The emission stage itself refuses to render with the wrong camera.
    with pytest.raises(ValueError, match="camera geometry"):
        evaluate_disk_emission_on_transfer_map(tmap, DISK, camera=other, solver_cfg=CFG)


@pytest.mark.parametrize(
    "solver_change",
    [
        {"rtol": 1e-9},
        {"atol": (1e-10,) * 8},
        {"horizon_buffer": 2e-2},
        {"background_radius": 900.0},
        {"axis_buffer": 2e-5},
        {"max_affine_span": 4000.0},
        {"max_rhs_evaluations": 40_000},
        {"max_step": 1.0},
    ],
)
def test_solver_tolerance_and_integration_limit_changes_are_rejected(
    small_map: tuple[PinholeCamera, DiskTransferMap], solver_change: dict[str, object]
) -> None:
    cam, tmap = small_map
    other = dataclasses.replace(CFG, **solver_change)
    with pytest.raises(ValueError, match="solver settings"):
        validate_transfer_map_compatibility(tmap, DISK, camera=cam, solver_cfg=other)


def test_spin_and_disk_boundary_changes_are_rejected(small_map: tuple[PinholeCamera, DiskTransferMap]) -> None:
    _, tmap = small_map
    with pytest.raises(ValueError, match="Incompatible spin"):
        evaluate_disk_emission_on_transfer_map(tmap, ThinDiskModel(chi=0.95, r_in_rg=R_IN, r_out_rg=R_OUT))
    with pytest.raises(ValueError, match="inner edge"):
        evaluate_disk_emission_on_transfer_map(tmap, ThinDiskModel(chi=CHI, r_in_rg=R_IN + 0.5, r_out_rg=R_OUT))
    with pytest.raises(ValueError, match="outer edge"):
        evaluate_disk_emission_on_transfer_map(tmap, ThinDiskModel(chi=CHI, r_out_rg=R_OUT + 1.0))


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("schema_version",), "beyond_the_event_horizon.disk_transfer_map.v1", "schema_version"),
        (("code_fingerprint_sha256",), "0" * 64, "code_fingerprint"),
        (("conventions", "camera_axes", "screen_right"), "-e_(phi_hat)", "conventions"),
        (("conventions", "sampling_pattern"), "jittered", "conventions"),
    ],
)
def test_schema_code_version_and_convention_changes_are_rejected(
    small_map: tuple[PinholeCamera, DiskTransferMap],
    tmp_path: Path,
    path: tuple[str, ...],
    value: str,
    message: str,
) -> None:
    cam, tmap = small_map
    meta = copy.deepcopy(tmap.metadata)
    target = meta
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    stale = dataclasses.replace(tmap, metadata=meta)
    with pytest.raises(ValueError, match=message):
        evaluate_disk_emission_on_transfer_map(stale, DISK, camera=cam, solver_cfg=CFG)

    # The same tampering is caught when the stale map is loaded from disk.
    npz_path, _ = save_disk_transfer_map(stale, tmp_path / "stale.npz")
    with pytest.raises(ValueError, match=message):
        load_disk_transfer_map(npz_path)


def test_saved_map_round_trip_preserves_fingerprint(
    small_map: tuple[PinholeCamera, DiskTransferMap], tmp_path: Path
) -> None:
    cam, tmap = small_map
    npz_path, json_path = save_disk_transfer_map(tmap, tmp_path / "ok.npz")
    loaded = load_disk_transfer_map(npz_path)
    assert json.loads(json_path.read_text(encoding="utf-8"))["code_fingerprint_sha256"] == geometry_code_fingerprint()
    validate_transfer_map_compatibility(loaded, DISK, camera=cam, solver_cfg=CFG)


# ---------------------------------------------------------------------------
# Optimized implementations vs the trusted scalar reference
# ---------------------------------------------------------------------------
def test_parallel_reference_is_bit_identical_to_serial() -> None:
    cam = make_first_light_camera(width=4, height=3)
    serial = compute_disk_transfer_map(cam, CHI, R_IN, R_OUT, CFG, workers=1)
    parallel = compute_disk_transfer_map(cam, CHI, R_IN, R_OUT, CFG, workers=2)
    for field in dataclasses.fields(DiskTransferMap):
        if field.name == "metadata":
            continue
        np.testing.assert_array_equal(getattr(parallel, field.name), getattr(serial, field.name), err_msg=field.name)
    assert parallel.metadata["execution"]["workers"] == 2


def test_batched_engine_matches_reference_image() -> None:
    cam = make_first_light_camera(width=8, height=5)
    ref = compute_disk_transfer_map(cam, CHI, R_IN, R_OUT, CFG)
    bat = compute_disk_transfer_map_batched(cam, CHI, R_IN, R_OUT, CFG)
    assert bat.metadata["engine"] != ref.metadata["engine"]

    np.testing.assert_array_equal(bat.status_codes, ref.status_codes)
    hits = ref.status_codes == HIT
    assert hits.sum() > 10
    np.testing.assert_array_equal(bat.prior_equatorial_crossings[hits], ref.prior_equatorial_crossings[hits])
    np.testing.assert_array_equal(bat.surface_side_code[hits], ref.surface_side_code[hits])
    np.testing.assert_allclose(bat.hit_radius_rg[hits], ref.hit_radius_rg[hits], rtol=0.0, atol=1e-7)

    ev_ref = evaluate_disk_emission_on_transfer_map(ref, DISK, camera=cam, solver_cfg=CFG)
    ev_bat = evaluate_disk_emission_on_transfer_map(bat, DISK, camera=cam, solver_cfg=CFG)
    np.testing.assert_allclose(ev_bat.frequency_shift_g, ev_ref.frequency_shift_g, rtol=1e-8, equal_nan=True)
    np.testing.assert_allclose(
        ev_bat.observed_bolometric_intensity_w_m2_sr,
        ev_ref.observed_bolometric_intensity_w_m2_sr,
        rtol=1e-7,
        atol=0.0,
    )
    assert float(np.nanmax(bat.sampled_max_norm_h_error)) < 1e-8
    assert float(np.nanmax(bat.sampled_max_scaled_q_error)) < 1e-8


def test_batched_engine_matches_reference_on_special_rays() -> None:
    frame = build_zamo_frame(100.0, math.radians(60.0), CHI)
    frame_s = build_zamo_frame(100.0, math.radians(80.0), 0.0)
    cases = [
        # (frame, chi, r_in, r_out, alpha, polar, expected status)
        (frame, CHI, R_IN, R_OUT, 0.028, 1.45 * math.pi, DiskRayStatus.DISK_HIT),  # foreground over shadow
        (frame, CHI, R_IN, R_OUT, 0.008, 1.35 * math.pi, DiskRayStatus.CAPTURED_NEAR_HORIZON),  # inner hole
        (frame_s, 0.0, 6.0, 18.0, 0.062, 1.52 * math.pi, DiskRayStatus.DISK_HIT),  # indirect underside
        (frame_s, 0.0, 6.0, 80.0, 0.062, 1.52 * math.pi, DiskRayStatus.DISK_HIT),  # opaque occlusion
        (frame, CHI, R_IN, R_OUT, 0.34, 0.0, DiskRayStatus.ESCAPED_BACKGROUND),  # outside r_out
    ]
    for fr, chi, r_in, r_out, alpha, polar, expected in cases:
        ph = initialize_camera_photon(fr, PinholeCamera.direction_from_sky_angles(alpha, polar))
        ref = trace_ray_with_thin_disk(ph, chi, r_in, r_out, CFG)
        bat = trace_photons_batched([ph], chi, r_in, r_out, CFG)
        assert ref.status == expected
        assert int(bat["status_codes"][0]) == DISK_STATUS_TO_CODE[expected]
        assert int(bat["prior_equatorial_crossings"][0]) == ref.prior_equatorial_crossings
        if ref.hit is not None:
            assert int(bat["surface_side_code"][0]) == ref.hit.surface_side_code
            assert float(bat["hit_radius_rg"][0]) == pytest.approx(ref.hit.radius, abs=1e-7)

    # Coplanar observer guard
    frame_eq = build_zamo_frame(50.0, 0.5 * math.pi, CHI)
    ph_eq = initialize_camera_photon(frame_eq, np.array([-1.0, 0.0, 0.0]))
    out = trace_photons_batched([ph_eq], CHI, R_IN, R_OUT, CFG)
    assert int(out["status_codes"][0]) == DISK_STATUS_TO_CODE[DiskRayStatus.UNSUPPORTED_COORDINATE_BOUNDARY]


# ---------------------------------------------------------------------------
# Sampling: geometry identity, downsampling, adaptive mask, measured convergence
# ---------------------------------------------------------------------------
def test_supersampled_camera_pixels_are_stratified_subpixel_centers() -> None:
    base = make_first_light_camera(width=4, height=3)
    k = 3
    hi = supersampled_camera(base, k)
    px_w = 2.0 * base.tan_half_hfov / base.width
    px_h = 2.0 * base.tan_half_vfov / base.height
    for row in range(base.height):
        for col in range(base.width):
            x0, y0 = base.pixel_tangent_offsets(row, col)
            for si in range(k):
                for sj in range(k):
                    x, y = hi.pixel_tangent_offsets(row * k + si, col * k + sj)
                    assert x == pytest.approx(x0 + ((sj + 0.5) / k - 0.5) * px_w, abs=1e-15)
                    assert y == pytest.approx(y0 - ((si + 0.5) / k - 0.5) * px_h, abs=1e-15)


def test_box_downsample_is_exact_mean_and_propagates_invalid_subrays() -> None:
    rad = np.arange(16, dtype=np.float64).reshape(4, 4)
    status = np.full((4, 4), HIT, dtype=np.uint8)
    status[3, 3] = DISK_STATUS_TO_CODE[DiskRayStatus.INTEGRATION_FAILURE]
    img, valid = box_downsample(rad, status, 2)
    assert img[0, 0] == pytest.approx(np.mean([0, 1, 4, 5]))
    assert img[1, 0] == pytest.approx(np.mean([8, 9, 12, 13]))
    assert valid.tolist() == [[True, True], [True, False]]
    assert math.isnan(img[1, 1])


def test_adaptive_mask_flags_outcome_edges_and_contrast_only() -> None:
    status = np.full((5, 6), DISK_STATUS_TO_CODE[DiskRayStatus.ESCAPED_BACKGROUND], dtype=np.uint8)
    rad = np.zeros((5, 6))
    status[:, 4:] = HIT
    rad[:, 4:] = 1.0
    mask = adaptive_refinement_mask(status, rad, rel_contrast=0.25)
    assert mask[:, 3:5].all()
    assert not mask[:, :3].any()
    assert not mask[:, 5].any()


def test_supersampling_converges_toward_8x8_reference() -> None:
    """Measured regression lock (batched engine, real traced sub-rays; reference = 8x8 sub-rays)."""
    base = make_first_light_camera(width=8, height=5)
    images: dict[int, np.ndarray] = {}
    for k in (1, 2, 4, 8):
        cam = supersampled_camera(base, k)
        tmap = compute_disk_transfer_map_batched(cam, CHI, R_IN, R_OUT, CFG)
        ev = evaluate_disk_emission_on_transfer_map(tmap, DISK, camera=cam, solver_cfg=CFG)
        img, valid = box_downsample(ev.observed_bolometric_intensity_w_m2_sr, tmap.status_codes, k)
        assert valid.all()
        images[k] = img
    ref = images[8]
    l1 = {k: float(np.sum(np.abs(images[k] - ref)) / np.sum(ref)) for k in (1, 2, 4)}
    flux = {k: abs(float(images[k].sum() - ref.sum())) / float(ref.sum()) for k in (1, 2, 4)}
    assert l1[4] < l1[2] < l1[1]
    assert flux[4] < flux[2] < flux[1]
    assert l1[4] < 0.05 and flux[4] < 0.02


def test_radiance_is_stable_under_solver_tolerance_refinement() -> None:
    cam = make_first_light_camera(width=8, height=5)
    results = {}
    for rtol in (1e-9, 1e-10, 1e-11, 1e-12):
        cfg = GeodesicSolverConfig(rtol=rtol, background_radius=1000.0)
        tmap = compute_disk_transfer_map_batched(cam, CHI, R_IN, R_OUT, cfg)
        ev = evaluate_disk_emission_on_transfer_map(tmap, DISK)
        results[rtol] = (tmap.status_codes, ev.observed_bolometric_intensity_w_m2_sr)
    s_ref, i_ref = results[1e-12]
    hits = s_ref == HIT
    prev = math.inf
    for rtol in (1e-9, 1e-10, 1e-11):
        status, img = results[rtol]
        np.testing.assert_array_equal(status, s_ref)
        dev = float(np.max(np.abs(img[hits] - i_ref[hits]) / i_ref[hits]))
        assert dev < 100.0 * rtol
        assert dev < prev
        prev = dev
