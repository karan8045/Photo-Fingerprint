"""Classical fingerprint ridge enhancement algorithms (Stage 3, Agent 3).

Implements pure NumPy / OpenCV / SciPy routines:
- Green-biased BGR -> grayscale conversion
- Foreground-masked CLAHE
- Smooth Hong-Wan-Jain style local mean/variance normalization with flat-region protection
- Gradient-tensor ridge orientation field [0, pi) and coherence/reliability map
- Oriented x-signature projection + 2D FFT ridge frequency estimation
- Vectorized oriented Gabor filter bank with circular angle interpolation
- Polarity skewness check and normalization (dark ridges on bright background)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.signal import find_peaks


_EPS = 1e-6


@dataclass(frozen=True)
class FrequencyEstimationResult:
    """Outputs of block-based ridge frequency estimation."""

    frequency_field: np.ndarray  # float32 (H, W), cycles/pixel >= 0.0
    valid_wavelengths_px: np.ndarray  # float32 (N,)
    valid_block_count: int
    total_fg_block_count: int
    valid_coverage: float
    window_size_px: int


@dataclass(frozen=True)
class PolarityResult:
    """Outputs of ridge polarity normalization."""

    image: np.ndarray  # uint8 (H, W)
    inverted: bool
    skewness: float
    median_minus_mean: float
    reason: str


def bgr_to_green_biased_gray(image_bgr: np.ndarray) -> np.ndarray:
    """Convert BGR uint8 image to grayscale favoring the green channel.

    Contactless finger photographs generally exhibit higher ridge-valley
    contrast in the green channel (stronger dermal hemoglobin absorption and
    sharper Bayer/optical resolution). Weights in RGB order: (0.20, 0.65, 0.15).
    """
    b = image_bgr[:, :, 0].astype(np.float32)
    g = image_bgr[:, :, 1].astype(np.float32)
    r = image_bgr[:, :, 2].astype(np.float32)
    gray = 0.15 * b + 0.65 * g + 0.20 * r
    return np.clip(np.rint(gray), 0, 255).astype(np.uint8)


def build_interior_and_glare_masks(
    raw_gray: np.ndarray,
    fg_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute slightly eroded interior mask and specular glare mask.

    Specular glare is detected as clipped-bright *flat* regions so normal
    bright ridge valleys are not mistakenly flagged as glare.
    """
    h, w = raw_gray.shape
    erode_rad = int(np.clip(round(min(h, w) * 0.015), 2, 6))
    ksize = 2 * erode_rad + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    interior = cv2.erode(fg_mask.astype(np.uint8), kernel, iterations=1) > 0
    if int(interior.sum()) < max(100, int(0.15 * fg_mask.sum())):
        interior = fg_mask.copy()

    # A real specular glare spot is a contiguous clipped-bright blob (>= 5x5 px),
    # whereas bright ridge valleys are thin. Opening isolates clipped blobs cleanly
    # and expanding slightly within saturated pixels covers the full glare rim.
    sat = (fg_mask & (raw_gray >= 248)).astype(np.uint8)
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    blob_core = cv2.morphologyEx(sat, cv2.MORPH_OPEN, open_k)
    if np.any(blob_core):
        dilate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        # Grow slightly to cover the exact saturated boundary and immediate rim.
        glare_u8 = cv2.dilate(blob_core, dilate_k, iterations=1)
        glare_u8 = np.maximum(glare_u8, sat & cv2.dilate(blob_core, dilate_k, iterations=2))
        glare_mask = (glare_u8 > 0) & fg_mask
    else:
        glare_mask = np.zeros_like(fg_mask, dtype=bool)

    return interior, glare_mask


def apply_masked_clahe(
    gray: np.ndarray,
    fg_mask: np.ndarray,
    *,
    clip_limit: float = 2.5,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> tuple[np.ndarray, np.ndarray]:
    """Apply CLAHE safely by filling background with foreground median first.

    Returns:
        ``(clahe_masked, clahe_filled)`` where ``clahe_masked`` sets background
        to 0 for clean inspection, and ``clahe_filled`` retains the median fill
        outside the mask to prevent boundary-edge artifacts in subsequent filters.
    """
    fg_pixels = gray[fg_mask]
    fill_value = int(np.median(fg_pixels)) if fg_pixels.size > 0 else 128

    padded = gray.copy()
    padded[~fg_mask] = fill_value

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    clahe_filled = clahe.apply(padded).astype(np.uint8)

    clahe_masked = clahe_filled.copy()
    clahe_masked[~fg_mask] = 0
    return clahe_masked, clahe_filled


def _masked_gaussian_blur(
    arr: np.ndarray,
    weight_mask: np.ndarray,
    sigma: float,
) -> np.ndarray:
    """Normalized Gaussian convolution respecting a binary/float weight mask."""
    num = cv2.GaussianBlur(arr * weight_mask, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REPLICATE)
    den = cv2.GaussianBlur(weight_mask, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REPLICATE)
    out = np.zeros_like(arr, dtype=np.float32)
    valid = den > 1e-4
    out[valid] = num[valid] / den[valid]
    return out


def local_normalize_hwj(
    clahe_filled: np.ndarray,
    fg_mask: np.ndarray,
    glare_mask: np.ndarray,
    *,
    sigma: float = 8.0,
    target_mean: float = 0.5,
    target_std: float = 0.2,
    min_local_std: float = 6.0,
    active_std_threshold: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Hong-Wan-Jain style local mean/variance normalization.

    Protects flat and low-variance regions via a variance floor ``min_local_std**2``
    so sensor noise is NOT amplified into fake ridge patterns.

    Returns:
        ``(normalized_01, norm_zero_mean, local_std, active_mask)``
        where ``normalized_01`` is ``float32`` in ``[0.0, 1.0]``.
    """
    img = clahe_filled.astype(np.float32)
    weight = (fg_mask & ~glare_mask).astype(np.float32)
    if float(weight.sum()) < 16.0:
        weight = fg_mask.astype(np.float32)

    local_mean = _masked_gaussian_blur(img, weight, sigma)
    local_mean_sq = _masked_gaussian_blur(img * img, weight, sigma)
    local_var = np.maximum(local_mean_sq - local_mean * local_mean, 0.0)
    local_std = np.sqrt(local_var).astype(np.float32)

    # Regularized denominator prevents amplifying noise in flat regions.
    denom = np.sqrt(local_var + (min_local_std * min_local_std))
    standardized = (img - local_mean) / np.maximum(denom, _EPS)

    # Softly attenuate pixels strictly below active contrast threshold.
    active_mask = fg_mask & ~glare_mask & (local_std >= active_std_threshold)
    zero_mean = (standardized * target_std).astype(np.float32)
    zero_mean[~fg_mask | glare_mask] = 0.0

    # Smooth attenuation for very low variance areas so flat regions stay flat.
    gain = np.clip((local_std - 1.0) / max(active_std_threshold, _EPS), 0.0, 1.0)
    zero_mean = (zero_mean * gain).astype(np.float32)

    normalized_01 = np.clip(target_mean + zero_mean, 0.0, 1.0).astype(np.float32)
    normalized_01[~fg_mask] = target_mean
    return normalized_01, zero_mean, local_std, active_mask


def estimate_orientation_field(
    norm_zero_mean: np.ndarray,
    fg_mask: np.ndarray,
    interior_mask: np.ndarray,
    glare_mask: np.ndarray,
    active_mask: np.ndarray,
    *,
    grad_presmooth_sigma: float = 1.0,
    tensor_sigma: float = 6.0,
    smooth_sigma: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate ridge tangent orientation [0, pi) and coherence/reliability [0, 1].

    Uses squared gradient tensor smoothing (Kass-Witkin / Hong-Wan-Jain):
        theta_ridge = (0.5 * atan2(2*Gxy, Gxx - Gyy) + pi/2) mod pi
        R = sqrt((Gxx - Gyy)^2 + (2*Gxy)^2) / (Gxx + Gyy + eps)
    """
    smooth_input = cv2.GaussianBlur(
        norm_zero_mean.astype(np.float32),
        (0, 0),
        sigmaX=grad_presmooth_sigma,
        borderType=cv2.BORDER_REPLICATE,
    )
    gx = cv2.Sobel(smooth_input, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth_input, cv2.CV_32F, 0, 1, ksize=3)

    valid_w = (interior_mask & ~glare_mask & active_mask).astype(np.float32)
    # Fall back to foreground mask if active mask is mostly empty (e.g., flat image).
    gxx = _masked_gaussian_blur(gx * gx, valid_w, tensor_sigma)
    gyy = _masked_gaussian_blur(gy * gy, valid_w, tensor_sigma)
    gxy = _masked_gaussian_blur(gx * gy, valid_w, tensor_sigma)

    vx = gxx - gyy
    vy = 2.0 * gxy
    energy = gxx + gyy

    coh_mag = np.sqrt(vx * vx + vy * vy)
    # Energy gate ensures tiny numerical noise on a flat patch cannot yield R ≈ 1.
    energy_gate = np.clip(energy / 1e-3, 0.0, 1.0)
    reliability = (coh_mag / (energy + _EPS)) * energy_gate
    reliability = np.clip(reliability, 0.0, 1.0).astype(np.float32)
    reliability[~fg_mask | glare_mask | ~active_mask] = 0.0

    # Raw ridge tangent angle in [0, pi)
    grad_double = np.arctan2(vy, vx)
    ridge_double = grad_double + np.pi  # shift by pi -> ridge tangent doubled-angle

    # Secondary weighted doubled-angle smoothing for smooth ridge flow
    w_orient = reliability * valid_w
    cos_2t = _masked_gaussian_blur(np.cos(ridge_double), w_orient, smooth_sigma)
    sin_2t = _masked_gaussian_blur(np.sin(ridge_double), w_orient, smooth_sigma)
    orientation = 0.5 * np.arctan2(sin_2t, cos_2t)
    orientation = np.mod(orientation, np.pi).astype(np.float32)
    # Guard floating-point rounding hitting exactly pi
    orientation[orientation >= np.pi] = 0.0
    orientation[~fg_mask] = 0.0

    return orientation, reliability


def _estimate_block_wavelength_x_signature(
    patch: np.ndarray,
    ridge_angle_rad: float,
    min_wl: float,
    max_wl: float,
) -> float | None:
    """Estimate local ridge wavelength via oriented Hong-Wan-Jain x-signature."""
    bh, bw = patch.shape
    center = (bw * 0.5, bh * 0.5)
    # Rotate so ridges run vertically (projection along columns = ridge axis).
    # Ridge tangent theta -> rotate by (pi/2 - theta) so tangent aligns with y-axis.
    rot_deg = math.degrees(ridge_angle_rad - math.pi * 0.5)
    rot_mat = cv2.getRotationMatrix2D(center, rot_deg, 1.0)
    rotated = cv2.warpAffine(
        patch,
        rot_mat,
        (bw, bh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    # Crop central square to avoid rotated corner replication artifacts.
    crop_len = max(8, int(round(min(bh, bw) * 0.68)))
    y0 = (bh - crop_len) // 2
    x0 = (bw - crop_len) // 2
    core = rotated[y0 : y0 + crop_len, x0 : x0 + crop_len]
    if core.shape[0] < 8 or core.shape[1] < 8:
        return None

    sig = core.mean(axis=0).astype(np.float64)
    sig -= sig.mean()
    sig_std = float(sig.std())
    patch_std = float(core.std())
    if sig_std < 0.03 or patch_std < 0.04:
        return None
    # Reject patches where the projected wave does not explain much of block variance.
    if (sig_std / max(patch_std, _EPS)) < 0.40:
        return None

    # Mild 1D smoothing suppresses pixel-level jitter before peak detection.
    if sig.size >= 7:
        sig = np.convolve(sig, np.array([0.2, 0.6, 0.2]), mode="same")

    min_dist = max(2, int(math.floor(min_wl * 0.75)))
    prom = max(0.03, 0.35 * sig_std)
    peaks, _ = find_peaks(sig, distance=min_dist, prominence=prom)
    if peaks.size < 2:
        return None

    diffs = np.diff(peaks).astype(np.float64)
    if diffs.size >= 2:
        cv = float(diffs.std() / max(diffs.mean(), _EPS))
        if cv > 0.35:
            return None

    wl = float(np.median(diffs))
    if not (min_wl <= wl <= max_wl):
        return None
    return wl


def _estimate_block_wavelength_fft(
    patch: np.ndarray,
    ridge_angle_rad: float,
    min_wl: float,
    max_wl: float,
) -> float | None:
    """Estimate local ridge wavelength via Hann-windowed 2D FFT peak aligned with normal."""
    bh, bw = patch.shape
    zm = patch.astype(np.float64) - float(patch.mean())
    if float(zm.std()) < 0.04:
        return None

    wy = np.hanning(bh)
    wx = np.hanning(bw)
    win = np.outer(wy, wx)
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(zm * win))) ** 2

    fy = np.fft.fftshift(np.fft.fftfreq(bh))
    fx = np.fft.fftshift(np.fft.fftfreq(bw))
    fx_grid, fy_grid = np.meshgrid(fx, fy)
    freq_mag = np.sqrt(fx_grid * fx_grid + fy_grid * fy_grid)

    f_min = 1.0 / max_wl
    f_max = 1.0 / min_wl
    band = (freq_mag >= f_min) & (freq_mag <= f_max)
    if not np.any(band):
        return None

    band_power = spectrum[band]
    median_power = float(np.median(band_power)) + 1e-12
    # Restrict peak search to positive half-plane to avoid conjugate double-counting.
    half_band = band & ((fy_grid > 0) | ((fy_grid == 0) & (fx_grid > 0)))
    if not np.any(half_band):
        return None

    masked = np.where(half_band, spectrum, 0.0)
    peak_idx = int(np.argmax(masked))
    py, px = np.unravel_index(peak_idx, masked.shape)
    peak_val = float(masked[py, px])
    peak_ratio = peak_val / median_power
    if peak_ratio < 10.0:
        return None

    # Check alignment of FFT wavevector with local ridge normal (theta + pi/2).
    f_peak_x = float(fx_grid[py, px])
    f_peak_y = float(fy_grid[py, px])
    f_peak = math.hypot(f_peak_x, f_peak_y)
    if f_peak <= _EPS:
        return None

    fft_angle = math.atan2(f_peak_y, f_peak_x) % math.pi
    normal_angle = (ridge_angle_rad + math.pi * 0.5) % math.pi
    angle_diff = abs(fft_angle - normal_angle)
    angle_diff = min(angle_diff, math.pi - angle_diff)
    if angle_diff > math.radians(35.0):
        return None

    # Local 3x3 weighted centroid refinement in frequency space for sub-bin accuracy.
    y1, y2 = max(0, py - 1), min(bh, py + 2)
    x1, x2 = max(0, px - 1), min(bw, px + 2)
    local_p = masked[y1:y2, x1:x2]
    p_sum = float(local_p.sum())
    if p_sum > 0:
        fx_ref = float((local_p * fx_grid[y1:y2, x1:x2]).sum() / p_sum)
        fy_ref = float((local_p * fy_grid[y1:y2, x1:x2]).sum() / p_sum)
        f_refined = math.hypot(fx_ref, fy_ref)
        if f_min <= f_refined <= f_max:
            f_peak = f_refined

    wl = 1.0 / f_peak
    if not (min_wl <= wl <= max_wl):
        return None
    return wl


def _run_frequency_pass(
    norm_zero_mean: np.ndarray,
    orientation: np.ndarray,
    reliability: np.ndarray,
    fg_mask: np.ndarray,
    glare_mask: np.ndarray,
    *,
    win_size: int,
    step: int,
    min_wl: float,
    max_wl: float,
    min_block_coherence: float,
) -> FrequencyEstimationResult:
    h, w = norm_zero_mean.shape
    half = win_size // 2

    freq_sum = np.zeros((h, w), dtype=np.float32)
    weight_sum = np.zeros((h, w), dtype=np.float32)
    valid_wls: list[float] = []
    valid_blocks = 0
    total_fg_blocks = 0

    for y0 in range(0, max(1, h - win_size + 1), step):
        y1 = min(h, y0 + win_size)
        if y1 - y0 < win_size:
            y0 = max(0, h - win_size)
            y1 = h
        for x0 in range(0, max(1, w - win_size + 1), step):
            x1 = min(w, x0 + win_size)
            if x1 - x0 < win_size:
                x0 = max(0, w - win_size)
                x1 = w

            fg_blk = fg_mask[y0:y1, x0:x1]
            fg_frac = float(fg_blk.mean())
            if fg_frac < 0.65:
                continue

            total_fg_blocks += 1

            glare_frac = float(glare_mask[y0:y1, x0:x1].mean())
            if glare_frac > 0.25:
                continue

            rel_blk = reliability[y0:y1, x0:x1]
            mean_rel = float(rel_blk[fg_blk].mean())
            if mean_rel < min_block_coherence:
                continue

            ori_blk = orientation[y0:y1, x0:x1]
            w_blk = rel_blk * fg_blk.astype(np.float32)
            c2 = float((np.cos(2.0 * ori_blk) * w_blk).sum())
            s2 = float((np.sin(2.0 * ori_blk) * w_blk).sum())
            if math.hypot(c2, s2) < _EPS:
                continue
            theta_blk = (0.5 * math.atan2(s2, c2)) % math.pi

            patch = norm_zero_mean[y0:y1, x0:x1]
            wl_x = _estimate_block_wavelength_x_signature(patch, theta_blk, min_wl, max_wl)
            wl_fft = _estimate_block_wavelength_fft(patch, theta_blk, min_wl, max_wl)

            wl: float | None = None
            conf = mean_rel
            if wl_x is not None and wl_fft is not None:
                # Prefer agreement between x-signature and FFT estimators.
                rel_diff = abs(wl_x - wl_fft) / max(0.5 * (wl_x + wl_fft), _EPS)
                if rel_diff <= 0.30:
                    wl = 0.55 * wl_x + 0.45 * wl_fft
                    conf = min(1.0, mean_rel * 1.15)
                else:
                    wl = wl_fft
                    conf = mean_rel * 0.85
            elif wl_fft is not None:
                wl = wl_fft
            elif wl_x is not None:
                wl = wl_x * 1.0  # already validated via CV and variance ratio

            if wl is None or not (min_wl <= wl <= max_wl):
                continue

            valid_blocks += 1
            valid_wls.append(wl)
            freq = float(1.0 / wl)

            # Accumulate with gentle center bias on each overlapping block.
            cy = 0.5 * (y0 + y1)
            cx = 0.5 * (x0 + x1)
            yy = np.arange(y0, y1, dtype=np.float32)[:, None]
            xx = np.arange(x0, x1, dtype=np.float32)[None, :]
            spatial_w = np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * (half * 0.75) ** 2)))
            bw_mat = (spatial_w * conf).astype(np.float32)

            freq_sum[y0:y1, x0:x1] += freq * bw_mat
            weight_sum[y0:y1, x0:x1] += bw_mat

    if valid_blocks == 0:
        return FrequencyEstimationResult(
            frequency_field=np.zeros((h, w), dtype=np.float32),
            valid_wavelengths_px=np.empty((0,), dtype=np.float32),
            valid_block_count=0,
            total_fg_block_count=total_fg_blocks,
            valid_coverage=0.0,
            window_size_px=win_size,
        )

    # Smooth valid frequencies across foreground and zero out unreliable blocks.
    raw_freq = np.zeros((h, w), dtype=np.float32)
    has_w = weight_sum > 1e-4
    raw_freq[has_w] = freq_sum[has_w] / weight_sum[has_w]

    smooth_freq = _masked_gaussian_blur(
        raw_freq,
        has_w.astype(np.float32),
        sigma=max(6.0, win_size * 0.4),
    )

    f_min = float(1.0 / max_wl)
    f_max = float(1.0 / min_wl)
    freq_field = np.zeros((h, w), dtype=np.float32)
    keep = fg_mask & ~glare_mask & (reliability >= 0.12) & (smooth_freq > 0.0)
    freq_field[keep] = np.clip(smooth_freq[keep], f_min, f_max)

    coverage = float(valid_blocks / max(total_fg_blocks, 1))
    return FrequencyEstimationResult(
        frequency_field=freq_field.astype(np.float32),
        valid_wavelengths_px=np.asarray(valid_wls, dtype=np.float32),
        valid_block_count=valid_blocks,
        total_fg_block_count=total_fg_blocks,
        valid_coverage=coverage,
        window_size_px=win_size,
    )


def estimate_frequency_field(
    norm_zero_mean: np.ndarray,
    orientation: np.ndarray,
    reliability: np.ndarray,
    fg_mask: np.ndarray,
    glare_mask: np.ndarray,
    *,
    min_wl: float = 3.0,
    max_wl: float = 40.0,
    min_block_coherence: float = 0.28,
) -> FrequencyEstimationResult:
    """Estimate local ridge frequency field (cycles/px), adapting window if needed.

    Uses a 32x32 window first (sharpest on curved ridges at standard wavelengths).
    If the image is large and too few valid blocks are found (e.g., macro capture
    with ridge wavelengths 15–38 px), retries with a 64x64 window and returns the
    stronger result.
    """
    h, w = norm_zero_mean.shape
    small_win = min(32, max(16, (min(h, w) // 2) * 2))
    if small_win % 2 == 1:
        small_win -= 1
    small_step = max(8, small_win // 2)

    primary = _run_frequency_pass(
        norm_zero_mean,
        orientation,
        reliability,
        fg_mask,
        glare_mask,
        win_size=small_win,
        step=small_step,
        min_wl=min_wl,
        max_wl=max_wl,
        min_block_coherence=min_block_coherence,
    )

    if min(h, w) >= 160 and primary.valid_coverage < 0.35:
        large_win = min(64, max(48, (min(h, w) // 3 // 2) * 2))
        if large_win > small_win and large_win <= min(h, w):
            secondary = _run_frequency_pass(
                norm_zero_mean,
                orientation,
                reliability,
                fg_mask,
                glare_mask,
                win_size=large_win,
                step=max(12, large_win // 3),
                min_wl=min_wl,
                max_wl=max_wl,
                min_block_coherence=min_block_coherence,
            )
            if secondary.valid_coverage > primary.valid_coverage:
                return secondary

    return primary


def _build_gabor_kernel(ridge_angle_rad: float, freq: float) -> np.ndarray:
    """Construct a symmetric, zero-DC, L1-normalized real Gabor kernel.

    ``ridge_angle_rad`` is the ridge tangent direction in [0, pi); the cosine
    carrier oscillates along the ridge normal ``ridge_angle_rad + pi/2``.
    """
    wavelength = 1.0 / max(freq, _EPS)
    sigma_x = max(1.0, 0.45 * wavelength)  # across ridge
    sigma_y = max(1.2, 0.55 * wavelength)  # along ridge
    k_half = int(np.clip(math.ceil(2.5 * max(sigma_x, sigma_y)), 5, 25))

    coords = np.arange(-k_half, k_half + 1, dtype=np.float32)
    xx, yy = np.meshgrid(coords, coords)

    phi = ridge_angle_rad + math.pi * 0.5
    cos_p = math.cos(phi)
    sin_p = math.sin(phi)
    x_rot = xx * cos_p + yy * sin_p
    y_rot = -xx * sin_p + yy * cos_p

    envelope = np.exp(
        -0.5 * ((x_rot * x_rot) / (sigma_x * sigma_x) + (y_rot * y_rot) / (sigma_y * sigma_y))
    )
    carrier = np.cos(2.0 * math.pi * freq * x_rot)
    kernel = (envelope * carrier).astype(np.float32)

    # Remove DC offset so flat areas always respond with exactly 0.
    kernel -= float(kernel.mean())
    l1 = float(np.abs(kernel).sum())
    if l1 > _EPS:
        kernel /= l1
    return kernel


def apply_gabor_filter_bank(
    norm_zero_mean: np.ndarray,
    orientation: np.ndarray,
    frequency_field: np.ndarray,
    reliability: np.ndarray,
    fg_mask: np.ndarray,
    glare_mask: np.ndarray,
    active_mask: np.ndarray,
    *,
    num_orientations: int = 16,
    max_freq_bands: int = 6,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Apply an oriented Gabor filter bank with circular angle interpolation.

    Unreliable, flat, glare, and background pixels are strictly masked to
    white (``255``) rather than hallucinating ridges.

    Returns:
        ``(gabor_uint8, raw_response_float32, used_freq_bands)``
    """
    h, w = norm_zero_mean.shape
    valid_freq_mask = fg_mask & ~glare_mask & (frequency_field > 0.0) & active_mask
    if not np.any(valid_freq_mask):
        white = np.full((h, w), 255, dtype=np.uint8)
        return white, np.zeros((h, w), dtype=np.float32), []

    freqs = frequency_field[valid_freq_mask]
    f_lo = float(np.percentile(freqs, 5))
    f_hi = float(np.percentile(freqs, 95))
    if f_hi - f_lo < 0.015:
        freq_bands = [float(np.median(freqs))]
    else:
        n_bands = int(np.clip(round((f_hi - f_lo) / 0.015) + 1, 2, max_freq_bands))
        freq_bands = [float(v) for v in np.linspace(f_lo, f_hi, n_bands)]

    # Assign each pixel its nearest frequency band index.
    freq_arr = np.asarray(freq_bands, dtype=np.float32)
    band_idx = np.argmin(np.abs(frequency_field[:, :, None] - freq_arr[None, None, :]), axis=2)

    # Circular linear interpolation across discrete orientation bins in [0, pi).
    angle_step = math.pi / num_orientations
    ori_pos = np.mod(orientation, math.pi) / angle_step
    bin0 = np.floor(ori_pos).astype(np.int32) % num_orientations
    bin1 = (bin0 + 1) % num_orientations
    frac = (ori_pos - np.floor(ori_pos)).astype(np.float32)

    response = np.zeros((h, w), dtype=np.float32)
    for b_i, f_val in enumerate(freq_bands):
        band_pixels = valid_freq_mask & (band_idx == b_i)
        if not np.any(band_pixels):
            continue

        needed_bins = set(np.unique(bin0[band_pixels]).tolist()) | set(
            np.unique(bin1[band_pixels]).tolist()
        )
        for o_i in sorted(needed_bins):
            angle = o_i * angle_step
            kernel = _build_gabor_kernel(angle, f_val)
            filtered = cv2.filter2D(
                norm_zero_mean.astype(np.float32),
                cv2.CV_32F,
                kernel,
                borderType=cv2.BORDER_REFLECT_101,
            )
            m0 = band_pixels & (bin0 == o_i)
            if np.any(m0):
                response[m0] += filtered[m0] * (1.0 - frac[m0])
            m1 = band_pixels & (bin1 == o_i)
            if np.any(m1):
                response[m1] += filtered[m1] * frac[m1]

    # Gate out low-reliability, flat, glare, and background pixels strictly.
    rel_gate = np.clip((reliability - 0.14) / 0.24, 0.0, 1.0)
    gate = (rel_gate * valid_freq_mask.astype(np.float32)).astype(np.float32)
    gated_response = (response * gate).astype(np.float32)

    # Smooth continuous stretch inside valid ridge areas; outside mask stays 255.
    active_resp = gated_response[valid_freq_mask & (rel_gate > 0.3)]
    if active_resp.size > 0:
        scale_val = max(float(np.percentile(np.abs(active_resp), 90)), 1e-4)
    else:
        scale_val = 1.0

    # Positive response = valley (bright), negative response = ridge (dark).
    mapped = 127.5 + 127.5 * np.tanh(1.8 * (gated_response / scale_val))
    gabor_u8 = np.clip(np.rint(mapped), 0, 255).astype(np.uint8)

    # Background, glare, and extremely unreliable regions strictly white (255).
    neutral_mask = ~fg_mask | glare_mask | ~active_mask | (frequency_field <= 0.0) | (rel_gate <= 0.0)
    gabor_u8[neutral_mask] = 255
    gated_response[neutral_mask] = 0.0

    return gabor_u8, gated_response, [round(f, 5) for f in freq_bands]


def normalize_ridge_polarity(
    gabor_u8: np.ndarray,
    clahe_filled: np.ndarray,
    fg_mask: np.ndarray,
    interior_mask: np.ndarray,
    glare_mask: np.ndarray,
    reliability: np.ndarray,
    *,
    enabled: bool = True,
    masked_out: np.ndarray | None = None,
) -> PolarityResult:
    """Ensure dark ridges on bright background inside the finger mask.

    Uses skewness and median-minus-mean on local CLAHE residual and Gabor output
    inside reliable interior pixels. Bright ridges on a dark background yield a
    positively skewed distribution (median < mean); symmetric sinusoids (|skew| ~ 0)
    are left untouched.
    """
    sample_mask = interior_mask & ~glare_mask & (reliability >= 0.30)
    if int(sample_mask.sum()) < 64:
        sample_mask = fg_mask & ~glare_mask

    if int(sample_mask.sum()) < 16:
        return PolarityResult(
            image=gabor_u8.copy(),
            inverted=False,
            skewness=0.0,
            median_minus_mean=0.0,
            reason="insufficient_samples",
        )

    # Measure local residual polarity on CLAHE image (preserves ridge width asymmetry).
    clahe_f = clahe_filled.astype(np.float32)
    local_mean = cv2.GaussianBlur(clahe_f, (0, 0), sigmaX=7.0, borderType=cv2.BORDER_REPLICATE)
    residual = (clahe_f - local_mean)[sample_mask]
    r_std = float(residual.std())
    if r_std > _EPS:
        r_centered = residual - float(residual.mean())
        clahe_skew = float(np.mean((r_centered / r_std) ** 3))
        clahe_med_minus_mean = float((np.median(residual) - np.mean(residual)) / r_std)
    else:
        clahe_skew = 0.0
        clahe_med_minus_mean = 0.0

    # Also measure Gabor interior distribution.
    g_vals = gabor_u8[sample_mask].astype(np.float32)
    g_std = float(g_vals.std())
    if g_std > _EPS:
        g_centered = g_vals - float(g_vals.mean())
        gabor_skew = float(np.mean((g_centered / g_std) ** 3))
        gabor_med_minus_mean = float((np.median(g_vals) - np.mean(g_vals)) / g_std)
    else:
        gabor_skew = 0.0
        gabor_med_minus_mean = 0.0

    combined_skew = clahe_skew if abs(clahe_skew) >= abs(gabor_skew) else gabor_skew
    combined_mmm = (
        clahe_med_minus_mean
        if abs(clahe_med_minus_mean) >= abs(gabor_med_minus_mean)
        else gabor_med_minus_mean
    )

    if not enabled:
        return PolarityResult(
            image=gabor_u8.copy(),
            inverted=False,
            skewness=round(combined_skew, 4),
            median_minus_mean=round(combined_mmm, 4),
            reason="disabled_by_config",
        )

    should_invert = False
    reason = "dark_ridges_already_or_symmetric"
    if clahe_skew > 0.20 and clahe_med_minus_mean < -0.05:
        should_invert = True
        reason = "clahe_positive_skew_bright_ridges"
    elif gabor_skew > 0.20 and gabor_med_minus_mean < -0.05:
        should_invert = True
        reason = "gabor_positive_skew_bright_ridges"
    elif clahe_med_minus_mean < -0.18 and gabor_med_minus_mean < -0.05:
        should_invert = True
        reason = "negative_median_minus_mean_bright_ridges"

    out = gabor_u8.copy()
    if should_invert:
        if masked_out is not None:
            invert_mask = fg_mask & (~masked_out)
            out[invert_mask] = 255 - out[invert_mask]
            out[masked_out] = 255
        else:
            out[fg_mask] = 255 - out[fg_mask]
    if masked_out is not None:
        out[masked_out] = 255
    # Always preserve white background outside finger mask.
    out[~fg_mask] = 255

    return PolarityResult(
        image=out,
        inverted=should_invert,
        skewness=round(combined_skew, 4),
        median_minus_mean=round(combined_mmm, 4),
        reason=reason,
    )
