"""Equirectangular roll, wrap-pad, and mask restore helpers."""

from typing import Dict, Tuple

import numpy as np


def compute_pad_width(width: int, pad_ratio: float = 0.20) -> int:
    """Compute integer wrap-pad width per side from pad_ratio."""
    return max(0, int(np.floor(width * pad_ratio)))


def roll_equirectangular(array: np.ndarray, shift: int) -> np.ndarray:
    """Circularly roll a 2D or 3D panorama along the width axis."""
    if shift == 0:
        return array.copy()
    return np.roll(array, shift=shift, axis=1)


def unroll_equirectangular(array: np.ndarray, shift: int) -> np.ndarray:
    """Reverse a circular roll by shifting by -shift."""
    if shift == 0:
        return array.copy()
    return np.roll(array, shift=-shift, axis=1)


def wrap_pad_equirectangular(array: np.ndarray, pad_width: int) -> np.ndarray:
    """Circularly pad left and right borders of an equirectangular array."""
    if pad_width <= 0:
        return array.copy()

    left_wrap = array[:, -pad_width:]
    right_wrap = array[:, :pad_width]
    return np.concatenate([left_wrap, array, right_wrap], axis=1)


def wrap_union_unpad_mask(
    mask: np.ndarray, pad_width: int, original_width: int
) -> np.ndarray:
    """
    Restore a padded mask to original width.

    Pad-margin detections are OR-ed back onto the opposite original edge so
    objects that wrap the 0/360 seam are not cropped away.
    """
    if pad_width <= 0:
        return mask.copy()

    center = mask[:, pad_width : pad_width + original_width].copy()
    left_pad = mask[:, :pad_width]
    right_pad = mask[:, pad_width + original_width : pad_width + original_width + pad_width]
    center[:, -pad_width:] = np.maximum(center[:, -pad_width:], left_pad)
    center[:, :pad_width] = np.maximum(center[:, :pad_width], right_pad)
    return center


def prepare_pano_for_sam(
    image: np.ndarray, pad_ratio: float = 0.20
) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    Roll by W//2 so the original seam sits in the center, then wrap-pad.

    Returns:
        Prepared image and restore metadata.
    """
    orig_h, orig_w = image.shape[:2]
    shift_x = orig_w // 2
    rolled = roll_equirectangular(image, shift_x)
    pad_width = compute_pad_width(orig_w, pad_ratio)
    prepared = wrap_pad_equirectangular(rolled, pad_width)
    meta = {
        "orig_width": orig_w,
        "orig_height": orig_h,
        "shift_x": shift_x,
        "pad_width": pad_width,
    }
    return prepared, meta


def restore_mask_to_original(mask: np.ndarray, meta: Dict[str, int]) -> np.ndarray:
    """Map a rolled+padded SAM mask back to original panorama coordinates."""
    unpadded = wrap_union_unpad_mask(
        mask, pad_width=meta["pad_width"], original_width=meta["orig_width"]
    )
    return unroll_equirectangular(unpadded, meta["shift_x"])
