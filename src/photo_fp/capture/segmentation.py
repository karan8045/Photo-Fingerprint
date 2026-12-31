"""Classical finger mask segmentation and rigid alignment (Agent 2 - Capture).

Segmentation strategy:
1. Primary: ``ycrcb_hsv_skin`` — combines YCrCb + HSV skin-tone cues with
   morphological cleanup, bridge breaking, contour hole-filling (so interior
   specular glare spots remain *inside* the mask for QC!), and geometric
   exclusion of thin straight high-contrast rectangular ruler bars.
2. Fallback 1: ``luminance_otsu_fallback`` — foreground/background Otsu
   thresholding (handles grayscale synthetic ridge patches or extreme lighting
   where chroma collapses).
3. Fallback 2: ``edge_contour_fallback`` — local gradient/Canny energy contour
   segmentation for low-contrast uneven illumination or full-frame ridges.
If none yields a plausible region of sufficient area and solidity, returns
``None`` so the caller rejects with ``QualityRejectionReason.FINGER_NOT_FOUND``.

Alignment & ROI crop:
- Principal axis computed via 2D PCA on mask coordinates.
- Rigid rotation (``scale=1.0``, expanded canvas to prevent clipping) aligns
  the finger vertically upright. Identical transform applied to BGR image
  (``INTER_CUBIC``) and mask (``INTER_NEAREST``) so they remain pixel-aligned.
- Preserves PPI scale exactly because rotation and cropping are rigid.
- Crops tightly around the finger mask with a small margin; when elongated
  (aspect ratio > 2.0), focuses on the distal fingertip pad (top ~65%).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


@dataclass
class SegmentationOutput:
    mask: np.ndarray | None
    method: str
    area_fraction: float = 0.0
    solidity: float = 0.0
    aspect_ratio: float = 0.0
    excluded_ruler_like_components: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AlignmentOutput:
    cropped_bgr: np.ndarray
    cropped_mask: np.ndarray
    rotation_angle_deg: float
    aspect_ratio: float
    distal_crop_applied: bool
    flipped_180: bool
    roi_bbox: tuple[int, int, int, int]
    metadata: dict[str, Any] = field(default_factory=dict)


def _odd_kernel_size(min_dim: int, frac: float, low: int = 3, high: int = 31) -> int:
    val = int(round(min_dim * frac))
    val = max(low, min(high, val))
    return val if val % 2 == 1 else val + 1


def _is_ruler_like_component(
    contour: np.ndarray,
    hsv: np.ndarray,
    img_h: int,
    img_w: int,
    *,
    skin_mode: bool,
) -> bool:
    """Detect thin straight rectangular bar components typical of rulers."""
    rect = cv2.minAreaRect(contour)
    rw, rh = rect[1]
    if rw < 1.0 or rh < 1.0:
        return True
    long_side = max(rw, rh)
    short_side = min(rw, rh)
    aspect_ratio = long_side / short_side
    rect_area = rw * rh
    area = float(cv2.contourArea(contour))
    extent = area / max(rect_area, 1.0)
    min_dim = float(min(img_h, img_w))

    # Very thin high-aspect-ratio strip is almost never a fingertip/finger
    if aspect_ratio >= 5.2:
        return True
    if short_side < 0.055 * min_dim and aspect_ratio >= 3.0:
        return True
    # Straight-edged highly rectangular elongated bar (classic ruler profile)
    if aspect_ratio >= 3.8 and extent >= 0.85:
        return True

    # Additional check for low-saturation straight rectangular bars
    if aspect_ratio >= 2.8 and extent >= 0.90:
        comp_mask = np.zeros((img_h, img_w), dtype=np.uint8)
        cv2.drawContours(comp_mask, [contour], -1, 255, thickness=cv2.FILLED)
        median_sat = float(np.median(hsv[:, :, 1][comp_mask > 0]))
        if median_sat < (40.0 if skin_mode else 28.0):
            return True

    return False


def _select_best_component(
    binary_mask: np.ndarray,
    hsv: np.ndarray,
    gray: np.ndarray,
    *,
    skin_mode: bool,
    min_area_frac: float = 0.03,
    min_solidity: float = 0.50,
    max_area_frac: float = 0.96,
) -> tuple[np.ndarray | None, float, float, float, int]:
    """Filter connected components and return the best plausible finger mask."""
    h, w = binary_mask.shape[:2]
    total_area = float(h * w)
    img_cx, img_cy = w * 0.5, h * 0.5
    max_dist = math.hypot(img_cx, img_cy) + 1e-6

    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, 0.0, 0.0, 0.0, 0

    best_score = -1.0
    best_contour: np.ndarray | None = None
    best_stats = (0.0, 0.0, 0.0)
    excluded_ruler_like = 0

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        area_frac = area / total_area
        if area_frac < min_area_frac or area_frac > max_area_frac:
            continue

        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        if hull_area <= 0.0:
            continue
        solidity = area / hull_area
        if solidity < min_solidity:
            continue

        if _is_ruler_like_component(cnt, hsv, h, w, skin_mode=skin_mode):
            excluded_ruler_like += 1
            continue

        rect = cv2.minAreaRect(cnt)
        rw, rh = rect[1]
        if rw < 1.0 or rh < 1.0:
            continue
        aspect_ratio = max(rw, rh) / min(rw, rh)
        min_side = min(rw, rh)
        if min_side < max(24.0, 0.06 * min(h, w)):
            continue

        # Centroid proximity to image center
        moments = cv2.moments(cnt)
        if moments["m00"] <= 0.0:
            continue
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        center_score = 1.0 - (math.hypot(cx - img_cx, cy - img_cy) / max_dist)

        # Penalize regions touching all 4 image borders (likely background misclassification)
        bx, by, bw, bh = cv2.boundingRect(cnt)
        touches = sum(
            [
                bx <= 1,
                by <= 1,
                (bx + bw) >= (w - 1),
                (by + bh) >= (h - 1),
            ]
        )
        border_penalty = 0.55 if touches == 4 else 0.90 if touches == 3 else 1.0

        # Check component isn't completely flat/textureless
        comp_tmp = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(comp_tmp, [cnt], -1, 255, thickness=cv2.FILLED)
        comp_std = float(np.std(gray[comp_tmp > 0]))
        if comp_std < 3.0:
            continue

        # Prefer plausible finger aspect ratio (1.1..3.8)
        if 1.05 <= aspect_ratio <= 3.8:
            ar_score = 1.0
        else:
            ar_score = max(0.35, 1.0 - 0.15 * abs(aspect_ratio - 2.0))

        # Combine area, centrality, solidity, aspect ratio
        area_score = min(1.0, area_frac / 0.35)
        score = (
            border_penalty
            * (0.38 * area_score + 0.27 * center_score + 0.20 * solidity + 0.15 * ar_score)
        )

        if score > best_score:
            best_score = score
            best_contour = cnt
            best_stats = (area_frac, solidity, aspect_ratio)

    if best_contour is None:
        return None, 0.0, 0.0, 0.0, excluded_ruler_like

    # Fill exterior contour to enclose interior holes (e.g., specular glare spots on finger pad)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(mask, [best_contour], -1, 255, thickness=cv2.FILLED)

    # Light smoothing to clean jagged pixel boundaries while keeping mask strictly {0, 255}
    smooth_k = _odd_kernel_size(min(h, w), 0.012, low=3, high=9)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (smooth_k, smooth_k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # Keep only the single largest contour after smoothing
    post_contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not post_contours:
        return None, 0.0, 0.0, 0.0, excluded_ruler_like
    largest = max(post_contours, key=cv2.contourArea)
    final_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(final_mask, [largest], -1, 255, thickness=cv2.FILLED)

    area = float(cv2.contourArea(largest))
    hull_area = float(cv2.contourArea(cv2.convexHull(largest)))
    area_frac = area / total_area
    solidity = area / hull_area if hull_area > 0.0 else 0.0
    if area_frac < min_area_frac or solidity < min_solidity:
        return None, 0.0, 0.0, 0.0, excluded_ruler_like

    return final_mask, area_frac, solidity, best_stats[2], excluded_ruler_like


def _skin_mask_candidate(image_bgr: np.ndarray, ycrcb: np.ndarray, hsv: np.ndarray) -> np.ndarray:
    """Broad YCrCb + HSV skin-tone mask excluding neutral gray/white rulers."""
    y_ch, cr_ch, cb_ch = cv2.split(ycrcb)
    h_ch, s_ch, v_ch = cv2.split(hsv)

    # Broadened skin chrominance range accommodating diverse skin tones & lighting
    # Excludes neutral gray/white (Cr≈128, Cb≈128, low S)
    ycrcb_skin = (
        (y_ch >= 22)
        & (cr_ch >= 131)
        & (cr_ch <= 178)
        & (cb_ch >= 72)
        & (cb_ch <= 128)
        & ((cr_ch.astype(np.int16) - cb_ch.astype(np.int16)) >= 12)
    )
    hsv_skin = (
        ((h_ch <= 30) | (h_ch >= 155))
        & (s_ch >= 18)
        & (s_ch <= 238)
        & (v_ch >= 22)
    )
    raw = np.where(ycrcb_skin & hsv_skin, 255, 0).astype(np.uint8)

    h, w = image_bgr.shape[:2]
    open_k = _odd_kernel_size(min(h, w), 0.015, low=3, high=11)
    close_k = _odd_kernel_size(min(h, w), 0.025, low=5, high=17)

    # Open first to break thin bridges to adjacent rulers/background artifacts
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    cleaned = cv2.morphologyEx(raw, cv2.MORPH_OPEN, k_open, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k_close, iterations=1)
    return cleaned


def _otsu_foreground_candidate(gray: np.ndarray) -> np.ndarray:
    """Otsu luminance segmentation preferring border-background polarity."""
    h, w = gray.shape[:2]
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh_hi = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, thresh_lo = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Choose polarity where the image border is mostly background (0)
    border = np.zeros((h, w), dtype=bool)
    band = max(2, min(8, min(h, w) // 40))
    border[:band, :] = True
    border[-band:, :] = True
    border[:, :band] = True
    border[:, -band:] = True

    hi_border_fg = float(np.mean(thresh_hi[border] > 0))
    lo_border_fg = float(np.mean(thresh_lo[border] > 0))
    chosen = thresh_hi if hi_border_fg <= lo_border_fg else thresh_lo

    open_k = _odd_kernel_size(min(h, w), 0.015, low=3, high=11)
    close_k = _odd_kernel_size(min(h, w), 0.028, low=5, high=19)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    cleaned = cv2.morphologyEx(chosen, cv2.MORPH_OPEN, k_open, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k_close, iterations=1)
    return cleaned


def _edge_contour_candidate(gray: np.ndarray) -> np.ndarray:
    """Local gradient/edge energy segmentation fallback (handles synthetic grayscale ridges)."""
    h, w = gray.shape[:2]
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)

    # Require meaningful gradient energy above flat/noisy background
    smooth_k = _odd_kernel_size(min(h, w), 0.035, low=7, high=25)
    energy = cv2.GaussianBlur(mag, (smooth_k, smooth_k), 0)
    e_max = float(np.max(energy))
    e_std = float(np.std(energy))
    if e_max < 15.0 or (e_std < 3.0 and float(np.mean(energy)) < 12.0):
        return np.zeros((h, w), dtype=np.uint8)

    # Handle full-frame textured ridge image where energy is uniformly high
    if float(np.percentile(energy, 15)) >= 14.0 and float(np.std(gray)) >= 18.0:
        return np.full((h, w), 255, dtype=np.uint8)

    e_u8 = np.clip((energy / max(e_max, 1e-6)) * 255.0, 0.0, 255.0).astype(np.uint8)
    _, binary = cv2.threshold(e_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    close_k = _odd_kernel_size(min(h, w), 0.035, low=7, high=25)
    open_k = _odd_kernel_size(min(h, w), 0.015, low=3, high=11)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k_close, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, k_open, iterations=1)
    return cleaned


def _suppress_exterior_straight_bars(
    mask: np.ndarray,
    gray: np.ndarray,
    hsv: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Suppress straight low-saturation high-contrast bars (e.g. ruler edge) if present."""
    # Only touch low-saturation pixels that could not be skin
    h, w = mask.shape[:2]
    low_sat = hsv[:, :, 1] < 20
    if not np.any(low_sat & (mask > 0)):
        return mask, 0

    edges = cv2.Canny(gray, 60, 180)
    min_line_len = max(40, int(0.25 * min(h, w)))
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=60,
        minLineLength=min_line_len,
        maxLineGap=10,
    )
    if lines is None:
        return mask, 0

    bar_mask = np.zeros((h, w), dtype=np.uint8)
    for line in np.asarray(lines).reshape(-1, 4):
        x1, y1, x2, y2 = (int(v) for v in line)
        cv2.line(bar_mask, (x1, y1), (x2, y2), 255, thickness=5)

    # Remove only low-saturation pixels sitting right on straight high-contrast lines
    to_remove = (bar_mask > 0) & low_sat
    removed_px = int(np.sum(to_remove & (mask > 0)))
    if removed_px == 0:
        return mask, 0
    out = mask.copy()
    out[to_remove] = 0
    return out, removed_px


def segment_finger(image_bgr: np.ndarray) -> SegmentationOutput:
    """Segment the primary finger region, excluding background and ruler bars."""
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # Reject completely flat/blank images immediately
    global_std = float(np.std(gray))
    if global_std < 3.5:
        return SegmentationOutput(
            mask=None,
            method="none",
            metadata={
                "segmentation_method": "none",
                "global_std": round(global_std, 3),
                "reason": "image_flat_or_blank",
            },
        )

    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    # 1. Primary: YCrCb + HSV skin-tone segmentation
    skin_raw = _skin_mask_candidate(image_bgr, ycrcb, hsv)
    skin_raw, suppressed_bar_px = _suppress_exterior_straight_bars(skin_raw, gray, hsv)
    mask, area_frac, solidity, aspect_ratio, excluded_bars = _select_best_component(
        skin_raw,
        hsv,
        gray,
        skin_mode=True,
    )
    if mask is not None:
        return SegmentationOutput(
            mask=mask,
            method="ycrcb_hsv_skin",
            area_fraction=area_frac,
            solidity=solidity,
            aspect_ratio=aspect_ratio,
            excluded_ruler_like_components=excluded_bars,
            metadata={
                "segmentation_method": "ycrcb_hsv_skin",
                "global_std": round(global_std, 3),
                "suppressed_bar_px": suppressed_bar_px,
            },
        )

    # 2. Fallback 1: Otsu luminance foreground segmentation (e.g. grayscale or dark finger)
    otsu_raw = _otsu_foreground_candidate(gray)
    mask, area_frac, solidity, aspect_ratio, excluded_otsu = _select_best_component(
        otsu_raw,
        hsv,
        gray,
        skin_mode=False,
    )
    if mask is not None:
        return SegmentationOutput(
            mask=mask,
            method="luminance_otsu_fallback",
            area_fraction=area_frac,
            solidity=solidity,
            aspect_ratio=aspect_ratio,
            excluded_ruler_like_components=excluded_bars + excluded_otsu,
            metadata={
                "segmentation_method": "luminance_otsu_fallback",
                "global_std": round(global_std, 3),
                "suppressed_bar_px": suppressed_bar_px,
            },
        )

    # 3. Fallback 2: Local gradient/edge contour segmentation (handles synthetic full-frame ridges)
    edge_raw = _edge_contour_candidate(gray)
    # Allow up to 1.0 area fraction ONLY when full-frame texture energy triggered
    allow_full = bool(np.all(edge_raw == 255))
    if allow_full:
        return SegmentationOutput(
            mask=edge_raw,
            method="edge_contour_fallback",
            area_fraction=1.0,
            solidity=1.0,
            aspect_ratio=float(max(h, w)) / float(max(1, min(h, w))),
            excluded_ruler_like_components=excluded_bars + excluded_otsu,
            metadata={
                "segmentation_method": "edge_contour_fallback",
                "full_frame_textured": True,
                "global_std": round(global_std, 3),
            },
        )

    mask, area_frac, solidity, aspect_ratio, excluded_edge = _select_best_component(
        edge_raw,
        hsv,
        gray,
        skin_mode=False,
    )
    if mask is not None:
        return SegmentationOutput(
            mask=mask,
            method="edge_contour_fallback",
            area_fraction=area_frac,
            solidity=solidity,
            aspect_ratio=aspect_ratio,
            excluded_ruler_like_components=excluded_bars + excluded_otsu + excluded_edge,
            metadata={
                "segmentation_method": "edge_contour_fallback",
                "global_std": round(global_std, 3),
            },
        )

    return SegmentationOutput(
        mask=None,
        method="none",
        excluded_ruler_like_components=excluded_bars + excluded_otsu + excluded_edge,
        metadata={
            "segmentation_method": "none",
            "global_std": round(global_std, 3),
            "reason": "no_plausible_finger_component",
        },
    )


def _estimate_principal_axis(mask: np.ndarray) -> tuple[float, float, float, float, float]:
    """Return ``(cx, cy, cv_angle_deg_to_vertical, major_len, minor_len)`` via PCA."""
    ys, xs = np.nonzero(mask > 0)
    if len(xs) < 10:
        h, w = mask.shape[:2]
        return w * 0.5, h * 0.5, 0.0, float(h), float(w)

    pts = np.column_stack((xs.astype(np.float64), ys.astype(np.float64)))
    mean = pts.mean(axis=0)
    centered = pts - mean
    cov = np.cov(centered, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)

    # Larger eigenvalue is the major axis
    major_idx = int(np.argmax(eigvals))
    minor_idx = 1 - major_idx
    major_vec = eigvecs[:, major_idx]
    minor_vec = eigvecs[:, minor_idx]

    proj_major = centered @ major_vec
    proj_minor = centered @ minor_vec
    major_len = float(proj_major.max() - proj_major.min())
    minor_len = max(1.0, float(proj_minor.max() - proj_minor.min()))

    # If region is nearly circular, avoid noisy arbitrary rotation
    if (major_len / minor_len) < 1.08:
        return float(mean[0]), float(mean[1]), 0.0, major_len, minor_len

    # Ensure major vector points downward (vy >= 0) so angle_cv is minimal in [-90, 90]
    vx, vy = float(major_vec[0]), float(major_vec[1])
    if vy < 0.0:
        vx, vy = -vx, -vy

    # Image coords (x right, y down): OpenCV positive angle rotates CCW visually.
    # Rotating theta (from +x toward +y) to +90 deg (+y vertical) uses angle_cv = theta - 90.
    theta_deg = math.degrees(math.atan2(vy, vx))
    angle_cv = theta_deg - 90.0
    return float(mean[0]), float(mean[1]), float(angle_cv), major_len, minor_len


def _rotate_rigid_no_clip(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    center: tuple[float, float],
    angle_cv_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate image and mask rigidly (scale=1.0) with expanded canvas so nothing clips."""
    if abs(angle_cv_deg) < 0.5:
        return image_bgr.copy(), mask.copy()

    h, w = image_bgr.shape[:2]
    mat = cv2.getRotationMatrix2D(center, angle_cv_deg, 1.0)
    abs_cos = abs(mat[0, 0])
    abs_sin = abs(mat[0, 1])

    new_w = int(math.ceil(h * abs_sin + w * abs_cos))
    new_h = int(math.ceil(h * abs_cos + w * abs_sin))
    mat[0, 2] += (new_w * 0.5) - center[0]
    mat[1, 2] += (new_h * 0.5) - center[1]

    rot_bgr = cv2.warpAffine(
        image_bgr,
        mat,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    rot_mask_raw = cv2.warpAffine(
        mask,
        mat,
        (new_w, new_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    rot_mask = np.where(rot_mask_raw > 127, 255, 0).astype(np.uint8)
    return rot_bgr, rot_mask


def _should_flip_180(rot_mask: np.ndarray, orig_mask: np.ndarray, angle_cv_deg: float) -> bool:
    """Flip upside-down fingers only when clearly asymmetric (edge touch or strong taper)."""
    h, w = rot_mask.shape[:2]
    ys, xs = np.nonzero(rot_mask > 0)
    if len(ys) == 0:
        return False

    # Check if rotated finger strongly touches one vertical boundary of its rotated bounding context
    y_min, y_max = int(ys.min()), int(ys.max())
    bh = y_max - y_min + 1
    if bh < 30:
        return False

    # If the original finger touched only the top border and not the bottom, and wasn't rotated > 100 deg
    if abs(angle_cv_deg) < 75.0:
        top_touch = bool(np.any(orig_mask[:2, :] > 0))
        bot_touch = bool(np.any(orig_mask[-2:, :] > 0))
        if top_touch and not bot_touch:
            return True
        if bot_touch and not top_touch:
            return False

    # Compare horizontal widths near top 15-25% vs bottom 15-25% (tips taper slightly narrower)
    t0 = y_min + int(bh * 0.08)
    t1 = y_min + int(bh * 0.22)
    b0 = y_max - int(bh * 0.22)
    b1 = y_max - int(bh * 0.08)
    top_widths = [int(np.sum(rot_mask[r, :] > 0)) for r in range(t0, max(t0 + 1, t1))]
    bot_widths = [int(np.sum(rot_mask[r, :] > 0)) for r in range(b0, max(b0 + 1, b1))]
    if not top_widths or not bot_widths:
        return False
    w_top = float(np.median(top_widths))
    w_bot = float(np.median(bot_widths))
    if w_top > 0.0 and w_bot > 0.0 and (w_bot / w_top) < 0.78:
        return True
    return False


def align_and_crop_finger(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    *,
    distal_aspect_threshold: float = 2.0,
    distal_keep_fraction: float = 0.65,
    margin_fraction: float = 0.06,
) -> AlignmentOutput:
    """Rotate finger upright (vertical long axis) and crop pixel-aligned fingertip ROI."""
    cx, cy, angle_cv_deg, major_len, minor_len = _estimate_principal_axis(mask)
    aspect_ratio = major_len / max(minor_len, 1.0)

    rot_bgr, rot_mask = _rotate_rigid_no_clip(image_bgr, mask, (cx, cy), angle_cv_deg)

    flipped_180 = False
    if _should_flip_180(rot_mask, mask, angle_cv_deg):
        rot_bgr = cv2.rotate(rot_bgr, cv2.ROTATE_180)
        rot_mask = cv2.rotate(rot_mask, cv2.ROTATE_180)
        flipped_180 = True
        angle_cv_deg += 180.0 if angle_cv_deg <= 0.0 else -180.0

    ys, xs = np.nonzero(rot_mask > 0)
    rh, rw = rot_mask.shape[:2]
    if len(xs) == 0:
        return AlignmentOutput(
            cropped_bgr=rot_bgr,
            cropped_mask=rot_mask,
            rotation_angle_deg=angle_cv_deg,
            aspect_ratio=aspect_ratio,
            distal_crop_applied=False,
            flipped_180=flipped_180,
            roi_bbox=(0, 0, rw, rh),
        )

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bw = x1 - x0
    bh = y1 - y0

    distal_crop_applied = False
    crop_y1 = y1
    if aspect_ratio > distal_aspect_threshold:
        distal_h = int(round(bh * distal_keep_fraction))
        crop_y1 = y0 + max(1, distal_h)
        distal_crop_applied = True

    pad = max(8, int(round(margin_fraction * max(bw, crop_y1 - y0))))
    cx0 = max(0, x0 - pad)
    cy0 = max(0, y0 - pad)
    cx1 = min(rw, x1 + pad)
    cy1 = min(rh, crop_y1 + pad)

    cropped_bgr = rot_bgr[cy0:cy1, cx0:cx1].copy()
    cropped_mask = rot_mask[cy0:cy1, cx0:cx1].copy()
    # Ensure exact strict invariants
    cropped_mask = np.where(cropped_mask > 127, 255, 0).astype(np.uint8)

    return AlignmentOutput(
        cropped_bgr=cropped_bgr,
        cropped_mask=cropped_mask,
        rotation_angle_deg=float(angle_cv_deg),
        aspect_ratio=float(aspect_ratio),
        distal_crop_applied=distal_crop_applied,
        flipped_180=flipped_180,
        roi_bbox=(cx0, cy0, cx1 - cx0, cy1 - cy0),
        metadata={
            "principal_axis_major_len_px": round(major_len, 2),
            "principal_axis_minor_len_px": round(minor_len, 2),
            "flipped_180": flipped_180,
            "distal_crop_applied": distal_crop_applied,
            "roi_bbox_rotated": [cx0, cy0, cx1 - cx0, cy1 - cy0],
            "rotated_canvas_shape": [int(rh), int(rw)],
        },
    )


def _count_foreground_spans(row_bool: np.ndarray, *, min_span_px: int, min_gap_px: int) -> int:
    """Count distinct foreground runs on a 1D boolean scanline, ignoring tiny noise notches."""
    idxs = np.nonzero(row_bool)[0]
    if idxs.size == 0:
        return 0
    # Split into contiguous runs
    splits = np.where(np.diff(idxs) > 1)[0] + 1
    runs = np.split(idxs, splits)
    # Merge runs separated by tiny gaps (< min_gap_px)
    merged: list[tuple[int, int]] = []
    for run in runs:
        start, end = int(run[0]), int(run[-1])
        if merged and (start - merged[-1][1] - 1) < min_gap_px:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return sum(1 for s, e in merged if (e - s + 1) >= min_span_px)


def detect_multi_finger_or_hand(aligned_mask: np.ndarray) -> dict[str, Any]:
    """Detect whether an aligned binary mask depicts multiple fingers or a whole hand.

    Uses purely geometric checks (zero quality-threshold loosening):
    - Contour solidity relative to convex hull
    - Deep convexity defects (finger webbing / valleys)
    - Horizontal scanlines across the upper 55% of the upright mask counting
      separated finger spans
    """
    fg = (aligned_mask > 127).astype(np.uint8) * 255
    ys, xs = np.nonzero(fg > 0)
    if xs.size == 0:
        return {
            "is_multi_finger_or_hand": False,
            "multi_finger_reason": None,
            "mask_solidity": 0.0,
            "deep_convexity_defects": 0,
            "max_upper_spans": 0,
            "rows_with_multi_spans": 0,
        }

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bw = max(1, x1 - x0)
    bh = max(1, y1 - y0)

    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(largest))
    hull_pts = cv2.convexHull(largest)
    hull_area = float(cv2.contourArea(hull_pts))
    solidity = area / hull_area if hull_area > 0.0 else 1.0

    # Deep convexity defects (classic inter-finger valleys)
    deep_defects = 0
    hull_idx = cv2.convexHull(largest, returnPoints=False)
    if hull_idx is not None and len(hull_idx) > 3 and len(largest) > 3:
        # Ensure strictly monotonic hull indices for OpenCV convexityDefects
        try:
            defects = cv2.convexityDefects(largest, hull_idx)
        except cv2.error:
            defects = None
        if defects is not None:
            min_depth_px = 0.09 * max(bh, bw)
            min_chord_px = 0.025 * bw
            for d in defects.reshape(-1, 4):
                s_i, e_i, _f_i, depth_q = int(d[0]), int(d[1]), int(d[2]), int(d[3])
                depth_px = depth_q / 256.0
                p_start = largest[s_i, 0]
                p_end = largest[e_i, 0]
                chord = float(math.hypot(float(p_end[0] - p_start[0]), float(p_end[1] - p_start[1])))
                if depth_px >= min_depth_px and chord >= min_chord_px:
                    deep_defects += 1

    # Upper-half horizontal scanlines counting separated fingers
    upper_end = y0 + max(1, int(round(bh * 0.55)))
    scan_rows = np.linspace(y0, max(y0, upper_end - 1), num=min(25, max(1, upper_end - y0))).astype(int)
    min_span_px = max(6, int(round(0.03 * bw)))
    min_gap_px = max(4, int(round(0.015 * bw)))
    span_counts = [
        _count_foreground_spans(fg[r, x0:x1] > 0, min_span_px=min_span_px, min_gap_px=min_gap_px)
        for r in scan_rows
    ]
    max_upper_spans = max(span_counts) if span_counts else 0
    rows_with_multi = sum(1 for c in span_counts if c >= 2)

    reason: str | None = None
    if deep_defects >= 2:
        reason = f"Detected {deep_defects} deep inter-finger convexity defects (solidity={solidity:.3f})."
    elif max_upper_spans >= 3 and rows_with_multi >= 2:
        reason = f"Detected {max_upper_spans} separated foreground spans across upper region."
    elif max_upper_spans >= 2 and rows_with_multi >= 3 and deep_defects >= 1:
        reason = (
            f"Detected {max_upper_spans} separated finger spans with {deep_defects} deep convexity defect(s)."
        )
    elif solidity < 0.78 and deep_defects >= 1:
        reason = f"Low silhouette solidity ({solidity:.3f}) with deep convexity defect indicates hand/multiple fingers."

    return {
        "is_multi_finger_or_hand": reason is not None,
        "multi_finger_reason": reason,
        "mask_solidity": round(solidity, 4),
        "deep_convexity_defects": deep_defects,
        "max_upper_spans": max_upper_spans,
        "rows_with_multi_spans": rows_with_multi,
    }
