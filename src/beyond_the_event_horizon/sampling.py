"""Supersampling and adaptive refinement built only from actually traced photon paths.

A ``k``-times supersampled pixel is the mean radiance of the ``k x k`` stratified sub-pixel
rays at sub-cell centers. Those directions are exactly the pixel centers of the same camera at
``k``-times the resolution (``supersampled_camera``), so supersampling never synthesizes data:
every value comes from a traced ray. Pixels containing any failed / unresolved sub-ray are
reported invalid instead of being averaged.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from beyond_the_event_horizon.observer import PinholeCamera
from beyond_the_event_horizon.transfer import DISK_STATUS_TO_CODE, DiskRayStatus

VALID_STATUS_CODES: tuple[int, ...] = tuple(
    DISK_STATUS_TO_CODE[s]
    for s in (DiskRayStatus.DISK_HIT, DiskRayStatus.CAPTURED_NEAR_HORIZON, DiskRayStatus.ESCAPED_BACKGROUND)
)


def supersampled_camera(camera: PinholeCamera, factor: int) -> PinholeCamera:
    """Return the camera whose pixel centers are the ``factor x factor`` sub-cell centers of ``camera``."""
    if isinstance(factor, bool) or not isinstance(factor, int) or factor < 1:
        raise ValueError(f"factor must be a positive integer, got {factor!r}.")
    return dataclasses.replace(camera, width=camera.width * factor, height=camera.height * factor)


def box_downsample(
    radiance_hi: np.ndarray, status_hi: np.ndarray, factor: int
) -> tuple[np.ndarray, np.ndarray]:
    """Average ``factor x factor`` blocks of a supersampled radiance image.

    Returns ``(radiance, valid)``; a pixel is valid only if all its sub-rays have a valid
    outcome (disk hit, captured, escaped). Invalid pixels get NaN radiance.
    """
    if isinstance(factor, bool) or not isinstance(factor, int) or factor < 1:
        raise ValueError(f"factor must be a positive integer, got {factor!r}.")
    hh, ww = radiance_hi.shape
    if status_hi.shape != (hh, ww) or hh % factor or ww % factor:
        raise ValueError("radiance/status shapes must match and be divisible by factor.")
    blocks = (hh // factor, factor, ww // factor, factor)
    valid_sub = np.isin(status_hi, VALID_STATUS_CODES) & np.isfinite(radiance_hi)
    valid = valid_sub.reshape(blocks).all(axis=(1, 3))
    mean = np.where(valid_sub, radiance_hi, 0.0).reshape(blocks).mean(axis=(1, 3))
    return np.where(valid, mean, np.nan), valid


def adaptive_refinement_mask(
    status: np.ndarray, radiance: np.ndarray, rel_contrast: float = 0.25
) -> np.ndarray:
    """Flag pixels needing sub-pixel rays: mixed outcomes or strong radiance contrast in the 3x3 neighbourhood.

    A pixel is flagged when any 8-neighbour has a different status code (shadow edge, disk inner
    or outer edge, lensed-image edge) or when ``|I_n - I| > rel_contrast * max(I_n, I)``.
    Invalid / non-finite pixels are always flagged.
    """
    if status.shape != radiance.shape:
        raise ValueError("status and radiance must have the same shape.")
    rad = np.where(np.isfinite(radiance), radiance, np.nan)
    s_pad = np.pad(status, 1, mode="edge")
    r_pad = np.pad(rad, 1, mode="edge")
    h, w = status.shape
    flag = ~np.isin(status, VALID_STATUS_CODES) | ~np.isfinite(radiance)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            s_n = s_pad[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            r_n = r_pad[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            with np.errstate(invalid="ignore"):
                contrast = np.abs(r_n - rad) > rel_contrast * np.fmax(r_n, rad)
            flag |= (s_n != status) | contrast
    return flag
