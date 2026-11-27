"""Actual selective adaptive rendering: work accounting, weights, determinism, invalid handling, limits, quality."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from beyond_the_event_horizon.adaptive import AdaptiveSamplingSettings, radiance_to_display_rgb, render_adaptive
from beyond_the_event_horizon.batch import compute_disk_transfer_map_batched
from beyond_the_event_horizon.disk import ThinDiskModel
from beyond_the_event_horizon.geodesics import GeodesicSolverConfig
from beyond_the_event_horizon.sampling import box_downsample, supersampled_camera
from beyond_the_event_horizon.transfer import evaluate_disk_emission_on_transfer_map, make_first_light_camera

CHI = 0.9
DISK = ThinDiskModel(chi=CHI, r_out_rg=30.0)
CFG = GeodesicSolverConfig(rtol=1e-10, background_radius=1000.0)
SETTINGS = AdaptiveSamplingSettings(refine_factor=3)


def _uniform(cam, k):  # noqa: ANN001, ANN202
    cam_k = supersampled_camera(cam, k)
    tmap = compute_disk_transfer_map_batched(cam_k, CHI, float(DISK.r_in_rg), 30.0, CFG)  # type: ignore[arg-type]
    ev = evaluate_disk_emission_on_transfer_map(tmap, DISK)
    return box_downsample(ev.observed_bolometric_intensity_w_m2_sr, tmap.status_codes, k)[0]


@pytest.fixture(scope="module")
def small() -> tuple:  # type: ignore[type-arg]
    cam = make_first_light_camera(width=8, height=5)
    return cam, render_adaptive(cam, CHI, DISK, CFG, SETTINGS)


def test_executed_work_is_counted_honestly(small: tuple) -> None:  # type: ignore[type-arg]
    cam, r = small
    w = r.work
    assert w["pilot_rays"] == cam.width * cam.height
    assert w["probe_rays"] == (cam.width + 1) * (cam.height + 1)
    assert w["refinement_rays"] == w["refined_pixels"] * (3 * 3 - 1)
    assert w["total_rays_traced"] == w["pilot_rays"] + w["probe_rays"] + w["refinement_rays"]
    assert w["refined_pixels"] == int(r.refined.sum()) > 0
    np.testing.assert_array_equal(r.sample_count, np.where(r.refined, 9, 1))
    assert r.completed and not r.invalid.any()


def test_refinement_is_selective_on_a_larger_view() -> None:
    cam = make_first_light_camera(width=32, height=18)
    r = render_adaptive(cam, CHI, DISK, CFG, SETTINGS)
    assert 0 < r.work["refined_pixels"] < cam.width * cam.height
    assert r.work["total_rays_traced"] < 9 * cam.width * cam.height  # fewer rays than uniform 3x3


def test_weights_and_subpixel_indexing_match_uniform_lattices(small: tuple) -> None:  # type: ignore[type-arg]
    cam, r = small
    u1, u3 = _uniform(cam, 1), _uniform(cam, 3)
    np.testing.assert_allclose(r.radiance[r.refined], u3[r.refined], rtol=1e-9)
    np.testing.assert_allclose(r.radiance[~r.refined], u1[~r.refined], rtol=1e-9)


def test_rendering_is_deterministic(small: tuple) -> None:  # type: ignore[type-arg]
    cam, r = small
    again = render_adaptive(cam, CHI, DISK, CFG, SETTINGS)
    np.testing.assert_array_equal(again.radiance, r.radiance)
    np.testing.assert_array_equal(again.refined, r.refined)


def test_failed_samples_make_pixels_invalid_not_dark() -> None:
    cam = make_first_light_camera(width=4, height=3)
    starved = dataclasses.replace(CFG, max_rhs_evaluations=300)  # many rays exhaust their budget
    r = render_adaptive(cam, CHI, DISK, starved, SETTINGS)
    assert r.invalid.any()
    assert np.all(np.isnan(r.radiance[r.invalid]))
    rgb, _ = radiance_to_display_rgb(r.radiance, r.invalid, r.incomplete)
    assert np.all(rgb[r.invalid] == (230, 30, 50))


def test_ray_limit_leaves_labelled_incomplete_result() -> None:
    cam = make_first_light_camera(width=8, height=5)
    limited = dataclasses.replace(SETTINGS, max_rays=60)
    r = render_adaptive(cam, CHI, DISK, CFG, limited)
    assert r.work["total_rays_traced"] <= 60
    assert not r.completed and r.incomplete.any()
    assert np.all(np.isnan(r.radiance[r.center_status == 0]))


def test_adaptive_beats_single_sampling_against_higher_uniform_estimate(small: tuple) -> None:  # type: ignore[type-arg]
    cam, r = small
    ref = _uniform(cam, 9)  # higher-sampled estimate, itself approximate
    u1 = _uniform(cam, 1)
    l1 = lambda img: float(np.sum(np.abs(img - ref)) / np.sum(ref))  # noqa: E731
    assert l1(r.radiance) < 0.5 * l1(u1)
