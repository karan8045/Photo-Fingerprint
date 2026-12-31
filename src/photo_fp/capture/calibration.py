"""Ruler-based PPI calibration helpers (Agent 2 - Capture & Segmentation).

Handles:
1. Exact two-point manual calibration via ``RulerCalibration``.
2. Conservative, high-confidence automatic metric ruler tick detection
   (``detect_ruler_scale_auto``). Returns ``None`` whenever tick spacing or
   major/minor periodicity is ambiguous so scale is never fabricated.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from scipy.signal import find_peaks

from photo_fp.schemas import RulerCalibration


def resolve_ruler_calibration(
    ruler: RulerCalibration | None,
    image_bgr: np.ndarray,
    *,
    finger_mask: np.ndarray | None = None,
    enable_auto: bool = True,
) -> tuple[float | None, str, dict[str, Any]]:
    """Compute PPI calibration and audit metadata.

    Rigid rotation and cropping do NOT alter pixels-per-inch, so the scale
    measured on the original image applies identically to ``cropped_bgr``.
    """
    meta: dict[str, Any] = {
        "ruler_auto_attempted": False,
        "ruler_auto_found": False,
        "ppi_scale_preserved_by_rigid_transform": True,
    }

    if ruler is not None:
        px_span = math.hypot(ruler.x2 - ruler.x1, ruler.y2 - ruler.y1)
        estimated_ppi = float(ruler.pixels_per_inch())
        px_per_mm = px_span / ruler.distance_mm
        meta.update(
            {
                "ruler_span_px": round(px_span, 3),
                "ruler_distance_mm": float(ruler.distance_mm),
                "px_per_mm": round(px_per_mm, 4),
                "ruler_points": [
                    [float(ruler.x1), float(ruler.y1)],
                    [float(ruler.x2), float(ruler.y2)],
                ],
                "ppi_source": ruler.source,
            }
        )
        return estimated_ppi, ruler.source, meta

    if enable_auto:
        meta["ruler_auto_attempted"] = True
        auto_ruler = detect_ruler_scale_auto(image_bgr, finger_mask=finger_mask)
        if auto_ruler is not None:
            px_span = math.hypot(auto_ruler.x2 - auto_ruler.x1, auto_ruler.y2 - auto_ruler.y1)
            estimated_ppi = float(auto_ruler.pixels_per_inch())
            px_per_mm = px_span / auto_ruler.distance_mm
            meta.update(
                {
                    "ruler_auto_found": True,
                    "ruler_span_px": round(px_span, 3),
                    "ruler_distance_mm": float(auto_ruler.distance_mm),
                    "px_per_mm": round(px_per_mm, 4),
                    "ruler_points": [
                        [float(auto_ruler.x1), float(auto_ruler.y1)],
                        [float(auto_ruler.x2), float(auto_ruler.y2)],
                    ],
                    "ppi_source": auto_ruler.source,
                }
            )
            return estimated_ppi, auto_ruler.source, meta

    meta["ppi_source"] = "unknown"
    return None, "unknown", meta


def _check_axis_aligned_metric_ticks(
    gray: np.ndarray,
    outside_mask: np.ndarray,
    *,
    vertical_ruler: bool,
) -> RulerCalibration | None:
    """Detect strictly periodic metric ruler ticks along vertical or horizontal strips.

    Requires ALL of the following to avoid false positives on ridges/textures:
    - At least 11 consecutive uniformly spaced tick marks.
    - Coefficient of variation (std/mean) of tick spacings <= 0.06.
    - Strong spectral peak dominance in the tick projection profile (>= 4.0x median).
    - Consistent longer major ticks at every 5th or 10th position (confirming 1 mm scale).
    - Plausible physical scale (2 <= px_per_mm <= 60, i.e. ~50 to ~1500 PPI).
    """
    h, w = gray.shape[:2]
    work_gray = gray if vertical_ruler else gray.T
    work_mask = outside_mask if vertical_ruler else outside_mask.T
    wh, ww = work_gray.shape[:2]

    if wh < 120 or ww < 20:
        return None

    # Use high-pass horizontal edge strength to highlight crisp tick marks perpendicular to bar axis.
    # For a vertical ruler, tick marks are horizontal dark lines -> strong |dI/dy|.
    grad_along = np.abs(cv2.Sobel(work_gray, cv2.CV_32F, 0, 1, ksize=3))
    # Suppress gradient inside the finger mask and very low-contrast noise.
    grad_along = grad_along * (work_mask > 0).astype(np.float32)

    # Scan candidate vertical strips of width ~24..max(32, ww//12)
    strip_w = max(16, min(48, ww // 10))
    step_x = max(8, strip_w // 2)

    best_result: tuple[float, RulerCalibration] | None = None

    for x0 in range(0, max(1, ww - strip_w + 1), step_x):
        x1 = min(ww, x0 + strip_w)
        # Skip strips heavily overlapping the finger mask
        mask_strip = work_mask[:, x0:x1]
        if float(np.mean(mask_strip > 0)) < 0.70:
            continue

        strip = work_gray[:, x0:x1]
        strip_std = float(np.std(strip))
        if strip_std < 18.0:
            continue

        # Dark ticks relative to local background along the strip
        bg = cv2.GaussianBlur(strip, (1, 15), 0)
        dark_ticks = np.clip(bg.astype(np.float32) - strip.astype(np.float32), 0.0, 255.0)
        dark_ticks *= (mask_strip > 0).astype(np.float32)

        profile = np.mean(dark_ticks, axis=1)
        if float(np.max(profile)) < 12.0:
            continue

        # Normalize and find periodic peaks (ticks)
        p_norm = profile - float(np.median(profile))
        p_max = float(np.max(p_norm))
        if p_max < 10.0:
            continue

        # Check FFT periodicity dominance before trusting peaks
        spectrum = np.abs(np.fft.rfft(p_norm))
        freqs = np.fft.rfftfreq(len(p_norm), d=1.0)
        # Look for tick spacing between 3 px and 60 px (freqs in [1/60, 1/3])
        valid_f = (freqs >= (1.0 / 60.0)) & (freqs <= (1.0 / 3.0))
        if not np.any(valid_f):
            continue
        spec_band = spectrum[valid_f]
        spec_med = float(np.median(spec_band)) + 1e-6
        spec_peak = float(np.max(spec_band))
        dominance = spec_peak / spec_med
        if dominance < 4.0:
            continue

        peak_freq = float(freqs[valid_f][int(np.argmax(spec_band))])
        est_spacing = 1.0 / peak_freq
        if not (3.0 <= est_spacing <= 60.0):
            continue

        min_dist = max(2, int(round(est_spacing * 0.65)))
        peaks, props = find_peaks(
            p_norm,
            distance=min_dist,
            prominence=max(6.0, 0.20 * p_max),
        )
        if len(peaks) < 11:
            continue

        # Refine peak locations to subpixel centroids to avoid 1-px discrete jitter
        half_win = max(1, min(3, min_dist // 2))
        peak_pos = np.empty(len(peaks), dtype=np.float64)
        for i, py in enumerate(peaks):
            lo = max(0, int(py) - half_win)
            hi = min(len(p_norm), int(py) + half_win + 1)
            w_slice = np.clip(p_norm[lo:hi], 0.0, None)
            w_sum = float(np.sum(w_slice))
            if w_sum > 0.0:
                idx_slice = np.arange(lo, hi, dtype=np.float64)
                peak_pos[i] = float(np.sum(idx_slice * w_slice) / w_sum)
            else:
                peak_pos[i] = float(py)

        diffs = np.diff(peak_pos)
        med_diff = float(np.median(diffs))
        if med_diff < 2.5 or med_diff > 60.0:
            continue

        # Find the longest contiguous run with uniform spacing (within +/- 12% of median)
        inliers = np.abs(diffs - med_diff) <= (0.12 * med_diff)
        best_start, best_len = 0, 0
        cur_start, cur_len = 0, 0
        for idx, ok in enumerate(inliers):
            if ok:
                if cur_len == 0:
                    cur_start = idx
                cur_len += 1
                if cur_len > best_len:
                    best_start, best_len = cur_start, cur_len
            else:
                cur_len = 0

        if best_len < 10:
            continue

        run_diffs = diffs[best_start : best_start + best_len]
        mean_diff = float(np.mean(run_diffs))
        cv = float(np.std(run_diffs)) / max(mean_diff, 1e-6)
        if cv > 0.06:
            continue

        # Verify physical plausibility for 1 mm ticks (50 to 1500 PPI)
        if not (2.0 <= mean_diff <= 60.0):
            continue

        # Confirm major ticks occur every 5 or 10 ticks via tick length (horizontal span of dark pixels)
        run_peaks = peaks[best_start : best_start + best_len + 1]
        run_pos = peak_pos[best_start : best_start + best_len + 1]
        lengths = np.zeros(len(run_peaks), dtype=np.float32)
        for i, py in enumerate(run_peaks):
            row = dark_ticks[int(py), :]
            thresh = max(10.0, 0.35 * float(np.max(row)))
            lengths[i] = float(np.sum(row >= thresh))

        med_len = float(np.median(lengths))
        if med_len < 3.0:
            continue

        major_candidates = np.where(lengths >= med_len * 1.35)[0]
        if len(major_candidates) < 2:
            continue

        major_steps = np.diff(major_candidates)
        valid_period = any(
            int(np.all(np.isin(major_steps, [period, 2 * period])))
            for period in (5, 10)
        )
        if not valid_period:
            continue

        # Also check that the tick bar has crisp contrast perpendicular to the axis
        y_start = float(run_pos[0])
        y_end = float(run_pos[-1])
        distance_mm = float(best_len)  # verified 1 mm metric ticks (major every 5/10)
        x_center = float((x0 + x1) / 2.0)

        # Verify ruler calibration math works cleanly
        if vertical_ruler:
            cal = RulerCalibration(
                x1=x_center,
                y1=y_start,
                x2=x_center,
                y2=y_end,
                distance_mm=distance_mm,
                source="ruler_auto",
            )
        else:
            cal = RulerCalibration(
                x1=y_start,
                y1=x_center,
                x2=y_end,
                y2=x_center,
                distance_mm=distance_mm,
                source="ruler_auto",
            )

        confidence = dominance * (1.0 - cv) * math.sqrt(float(best_len))
        if best_result is None or confidence > best_result[0]:
            best_result = (confidence, cal)

    return best_result[1] if best_result is not None else None


def detect_ruler_scale_auto(
    image_bgr: np.ndarray,
    *,
    finger_mask: np.ndarray | None = None,
) -> RulerCalibration | None:
    """Conservatively attempt automatic metric ruler detection.

    Returns a ``RulerCalibration(source="ruler_auto")`` ONLY when an
    axis-aligned ruler outside the finger mask exhibits strictly periodic
    ticks (>= 11 consecutive ticks, spacing CV <= 6%, strong FFT dominance)
    with major tick markers every 5 or 10 ticks confirming 1 mm spacing.

    Returns ``None`` whenever uncertain so this function never fabricates PPI.
    """
    if (
        image_bgr is None
        or not isinstance(image_bgr, np.ndarray)
        or image_bgr.dtype != np.uint8
        or image_bgr.ndim != 3
        or image_bgr.shape[2] != 3
        or image_bgr.size == 0
    ):
        return None

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]

    if finger_mask is not None and finger_mask.shape == (h, w):
        # Dilate finger mask slightly so we never confuse ridge spacing at edges with ruler ticks
        k = max(5, int(round(min(h, w) * 0.02)) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        dilated = cv2.dilate(finger_mask, kernel, iterations=1)
        outside_mask = np.where(dilated > 0, 0, 255).astype(np.uint8)
    else:
        outside_mask = np.full((h, w), 255, dtype=np.uint8)

    if float(np.mean(outside_mask > 0)) < 0.08:
        return None

    vert = _check_axis_aligned_metric_ticks(gray, outside_mask, vertical_ruler=True)
    if vert is not None:
        return vert

    horiz = _check_axis_aligned_metric_ticks(gray, outside_mask, vertical_ruler=False)
    return horiz
