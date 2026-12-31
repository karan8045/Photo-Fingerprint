"""Image quality metrics and rejection gate logic (Agent 2 - Capture).

All primary QC metrics (blur, glare, exposure) are computed INSIDE the
segmented finger mask whenever available so a sharp/bright/dark background
or ruler does NOT mask a defective fingertip capture. Whole-image metrics
are always recorded alongside in metadata for full auditability.

For blur variance specifically, the mask is slightly eroded before indexing
the Laplacian map so the sharp finger-to-background silhouette boundary does
not artificially inflate focus variance on an out-of-focus finger.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from photo_fp.config import NormalizationConfig, QualityThresholds
from photo_fp.schemas import QualityRejectionReason


@dataclass
class QualityMetrics:
    blur_variance: float
    blur_variance_whole: float
    blur_variance_mask: float | None
    glare_fraction: float
    glare_fraction_whole: float
    glare_fraction_mask: float | None
    mean_brightness: float
    mean_brightness_whole: float
    mean_brightness_mask: float | None
    underexposed_fraction: float
    underexposed_fraction_whole: float
    underexposed_fraction_mask: float | None
    overexposed_fraction: float
    overexposed_fraction_whole: float
    overexposed_fraction_mask: float | None
    raw_width: int
    raw_height: int
    cropped_width: int | None
    cropped_height: int | None
    metadata: dict[str, Any]


def _erode_interior_mask(mask: np.ndarray) -> np.ndarray:
    """Erode mask slightly so the outer finger-background edge doesn't skew blur variance."""
    h, w = mask.shape[:2]
    ys, xs = np.nonzero(mask > 0)
    if len(xs) == 0:
        return mask
    span = min(int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
    k = max(3, min(15, int(round(span * 0.04)) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    eroded = cv2.erode(mask, kernel, iterations=1)
    # Only use eroded mask if it retains enough interior area
    if int(np.sum(eroded > 0)) >= max(64, int(0.15 * np.sum(mask > 0))):
        return eroded
    return mask


def compute_quality_metrics(
    image_bgr: np.ndarray,
    *,
    mask: np.ndarray | None,
    cropped_shape: tuple[int, int] | None = None,
) -> QualityMetrics:
    """Compute whole-image and mask-scoped quality metrics."""
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    lap = cv2.Laplacian(gray, cv2.CV_64F)
    blur_whole = float(lap.var())

    glare_map = (hsv[:, :, 2] >= 240) & (hsv[:, :, 1] <= 35)
    glare_whole = float(np.mean(glare_map))

    mean_whole = float(np.mean(gray))
    under_whole = float(np.mean(gray <= 20))
    over_whole = float(np.mean(gray >= 245))

    blur_mask: float | None = None
    glare_mask: float | None = None
    mean_mask: float | None = None
    under_mask: float | None = None
    over_mask: float | None = None
    eroded_px = 0
    mask_px = 0

    if mask is not None and mask.shape == (h, w) and np.any(mask > 0):
        fg = mask > 0
        mask_px = int(np.sum(fg))

        interior = _erode_interior_mask(mask) > 0
        eroded_px = int(np.sum(interior))
        blur_mask = float(lap[interior].var())

        glare_mask = float(np.mean(glare_map[fg]))
        fg_gray = gray[fg]
        mean_mask = float(np.mean(fg_gray))
        under_mask = float(np.mean(fg_gray <= 20))
        over_mask = float(np.mean(fg_gray >= 245))

    crop_h, crop_w = cropped_shape if cropped_shape is not None else (None, None)

    blur_primary = blur_mask if blur_mask is not None else blur_whole
    glare_primary = glare_mask if glare_mask is not None else glare_whole
    mean_primary = mean_mask if mean_mask is not None else mean_whole
    under_primary = under_mask if under_mask is not None else under_whole
    over_primary = over_mask if over_mask is not None else over_whole

    meta: dict[str, Any] = {
        "metrics_scope": "finger_mask" if mask_px > 0 else "whole_image_fallback",
        "mask_pixels": mask_px,
        "blur_interior_pixels": eroded_px,
        "blur_variance_whole": round(blur_whole, 3),
        "blur_variance_mask": round(blur_mask, 3) if blur_mask is not None else None,
        "glare_fraction_whole": round(glare_whole, 5),
        "glare_fraction_mask": round(glare_mask, 5) if glare_mask is not None else None,
        "mean_brightness_whole": round(mean_whole, 3),
        "mean_brightness_mask": round(mean_mask, 3) if mean_mask is not None else None,
        "underexposed_fraction_whole": round(under_whole, 5),
        "underexposed_fraction_mask": round(under_mask, 5) if under_mask is not None else None,
        "overexposed_fraction_whole": round(over_whole, 5),
        "overexposed_fraction_mask": round(over_mask, 5) if over_mask is not None else None,
        "quality_score_note": "Heuristic M2 capture QC score (0-100); NOT calibrated NFIQ.",
    }

    return QualityMetrics(
        blur_variance=blur_primary,
        blur_variance_whole=blur_whole,
        blur_variance_mask=blur_mask,
        glare_fraction=glare_primary,
        glare_fraction_whole=glare_whole,
        glare_fraction_mask=glare_mask,
        mean_brightness=mean_primary,
        mean_brightness_whole=mean_whole,
        mean_brightness_mask=mean_mask,
        underexposed_fraction=under_primary,
        underexposed_fraction_whole=under_whole,
        underexposed_fraction_mask=under_mask,
        overexposed_fraction=over_primary,
        overexposed_fraction_whole=over_whole,
        overexposed_fraction_mask=over_mask,
        raw_width=w,
        raw_height=h,
        cropped_width=crop_w,
        cropped_height=crop_h,
        metadata=meta,
    )


def evaluate_quality_gates(
    metrics: QualityMetrics,
    *,
    finger_found: bool,
    q: QualityThresholds,
    norm: NormalizationConfig,
) -> tuple[bool, float, list[QualityRejectionReason]]:
    """Apply explicit quality rejection gates and compute heuristic [0, 100] score."""
    reasons: list[QualityRejectionReason] = []

    if metrics.raw_width < q.min_image_width or metrics.raw_height < q.min_image_height:
        reasons.append(QualityRejectionReason.LOW_RESOLUTION)

    if not finger_found:
        reasons.append(QualityRejectionReason.FINGER_NOT_FOUND)
    elif metrics.cropped_width is not None and metrics.cropped_height is not None:
        if (
            metrics.cropped_width < norm.min_cropped_side_px
            or metrics.cropped_height < norm.min_cropped_side_px
        ):
            if QualityRejectionReason.LOW_RESOLUTION not in reasons:
                reasons.append(QualityRejectionReason.LOW_RESOLUTION)

    if metrics.blur_variance < q.min_blur_variance:
        reasons.append(QualityRejectionReason.BLUR_EXCESSIVE)

    if (
        metrics.mean_brightness < q.min_mean_brightness
        or metrics.underexposed_fraction > q.max_underexposed_fraction
    ):
        reasons.append(QualityRejectionReason.EXPOSURE_TOO_DARK)

    if (
        metrics.mean_brightness > q.max_mean_brightness
        or metrics.overexposed_fraction > q.max_overexposed_fraction
    ):
        reasons.append(QualityRejectionReason.EXPOSURE_TOO_BRIGHT)

    if metrics.glare_fraction > q.max_glare_fraction:
        reasons.append(QualityRejectionReason.GLARE_EXCESSIVE)

    # Heuristic quality score (0-100); explicitly NOT NFIQ
    if not finger_found:
        score = 0.0
    else:
        score = 100.0
        if metrics.blur_variance < q.min_blur_variance:
            deficit = (q.min_blur_variance - metrics.blur_variance) / max(q.min_blur_variance, 1.0)
            score -= min(45.0, deficit * 45.0)
        elif metrics.blur_variance < q.min_blur_variance * 1.5:
            # Mild penalty when barely above blur threshold
            frac = (q.min_blur_variance * 1.5 - metrics.blur_variance) / max(q.min_blur_variance * 0.5, 1.0)
            score -= 6.0 * frac

        if metrics.glare_fraction > q.max_glare_fraction:
            score -= min(40.0, (metrics.glare_fraction - q.max_glare_fraction) * 250.0)
        elif metrics.glare_fraction > 0.02:
            score -= (metrics.glare_fraction - 0.02) * 80.0

        if metrics.mean_brightness < q.min_mean_brightness:
            score -= min(40.0, (q.min_mean_brightness - metrics.mean_brightness) * 1.2)
        if metrics.underexposed_fraction > q.max_underexposed_fraction:
            score -= min(25.0, (metrics.underexposed_fraction - q.max_underexposed_fraction) * 60.0)

        if metrics.mean_brightness > q.max_mean_brightness:
            score -= min(40.0, (metrics.mean_brightness - q.max_mean_brightness) * 1.2)
        if metrics.overexposed_fraction > q.max_overexposed_fraction:
            score -= min(25.0, (metrics.overexposed_fraction - q.max_overexposed_fraction) * 60.0)

        if QualityRejectionReason.LOW_RESOLUTION in reasons:
            score -= 35.0

    score = float(np.clip(score, 0.0, 100.0))

    # Deduplicate while preserving order
    dedup_reasons = list(dict.fromkeys(reasons))
    is_acceptable = (len(dedup_reasons) == 0) and (score >= q.min_capture_quality_score)
    if not is_acceptable and not dedup_reasons:
        dedup_reasons.append(QualityRejectionReason.LOW_RIDGE_CLARITY)

    return is_acceptable, score, dedup_reasons
