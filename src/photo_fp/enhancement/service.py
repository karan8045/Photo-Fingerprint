"""Stage 3: Normalization, Orientation, Frequency, Gabor, 500 PPI (Agent 3 owns).

Exports:
- ``StubEnhancementProcessor``: M1 contract-compliant stub (preserved for compatibility).
- ``EnhancementProcessorService``: Real classical M2 Stage 3 implementation
  (``is_stub=False``) using OpenCV/NumPy/SciPy.
"""

from __future__ import annotations

import cv2
import numpy as np

from photo_fp.config import AppConfig, load_config
from photo_fp.enhancement.algorithms import (
    apply_gabor_filter_bank,
    apply_masked_clahe,
    bgr_to_green_biased_gray,
    build_interior_and_glare_masks,
    estimate_frequency_field,
    estimate_orientation_field,
    local_normalize_hwj,
    normalize_ridge_polarity,
)
from photo_fp.schemas import CaptureResult, EnhancementResult, QualityRejectionReason


class StubEnhancementProcessor:
    """M1 stub implementation of ``EnhancementProcessor``."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or load_config()

    def enhance(self, capture: CaptureResult) -> EnhancementResult:
        if not capture.is_acceptable or capture.cropped_bgr is None:
            reasons = list(capture.rejection_reasons) or [QualityRejectionReason.FINGER_NOT_FOUND]
            return EnhancementResult(
                quality_score=0.0,
                is_acceptable=False,
                rejection_reasons=reasons,
                is_stub=True,
                metadata={"stub_note": "M1 STUB: skipped enhancement due to rejected capture."},
            )

        gray = cv2.cvtColor(capture.cropped_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        # Placeholder CLAHE preview (basic contrast stretch only — marked stub)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        clahe_gray = clahe.apply(gray).astype(np.uint8)

        # Placeholder normalized grayscale [0.0, 1.0] float32
        normalized_gray = (clahe_gray.astype(np.float32) / 255.0).astype(np.float32)

        # Placeholder constant orientation/frequency fields (NOT real ridge fields)
        orientation_field = np.zeros((h, w), dtype=np.float32)
        frequency_field = np.full((h, w), 0.1, dtype=np.float32)

        # Placeholder "gabor_enhanced" passes grayscale through with no invented ridges
        gabor_enhanced = clahe_gray.copy()

        # Optional mirror flag honoring config (still clearly labeled stub)
        mirrored_applied = bool(self.config.normalization.mirror_contactless_to_contact)
        scaled_500ppi_gray = cv2.flip(gabor_enhanced, 1) if mirrored_applied else gabor_enhanced.copy()

        quality_score = float(capture.quality_score)
        is_acceptable = quality_score >= self.config.quality.min_enhancement_quality_score
        reasons: list[QualityRejectionReason] = []
        if not is_acceptable:
            reasons.append(QualityRejectionReason.LOW_RIDGE_CLARITY)

        return EnhancementResult(
            clahe_gray=clahe_gray if is_acceptable else None,
            normalized_gray=normalized_gray if is_acceptable else None,
            orientation_field=orientation_field if is_acceptable else None,
            frequency_field=frequency_field if is_acceptable else None,
            gabor_enhanced=gabor_enhanced if is_acceptable else None,
            scaled_500ppi_gray=scaled_500ppi_gray if is_acceptable else None,
            mirrored_applied=mirrored_applied,
            polarity_inverted=False,
            quality_score=quality_score,
            is_acceptable=is_acceptable,
            rejection_reasons=reasons,
            is_stub=True,
            metadata={
                "stub_note": (
                    "M1 STUB: placeholder orientation/frequency/Gabor outputs only; "
                    "does NOT extract or invent real fingerprint ridges."
                ),
                "shape": [int(h), int(w)],
            },
        )


class EnhancementProcessorService:
    """Real classical M2 Stage 3 implementation of ``EnhancementProcessor``.

    Pipeline stages:
    - BGR -> green-biased luminance grayscale
    - 3a: Foreground-masked CLAHE (clipLimit=2.5, tileGridSize=(8, 8))
    - 3b: Hong-Wan-Jain local mean/variance normalization (flat-region protected)
    - 3c: Gradient-tensor ridge orientation field [0, pi) + coherence gate
    - 3d: Oriented x-signature & 2D FFT ridge frequency field + coverage gate
    - 3e: Vectorized oriented Gabor filter bank (masked strictly to white outside)
    - 3f: 500 PPI scaling (ruler PPI or explicit ridge-spacing fallback)
    - 3g: Horizontal mirroring (contactless -> contact convention)
    - 3h: Polarity normalization (dark ridges on bright background)
    """

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        clahe_clip_limit: float = 2.5,
        clahe_tile_grid_size: tuple[int, int] = (8, 8),
        gabor_orientation_bins: int = 16,
        min_mean_coherence: float = 0.25,
        min_valid_freq_coverage: float = 0.15,
        max_upscale_factor: float = 4.0,
        min_scale_factor: float = 0.10,
        max_scaled_side_px: int = 4096,
    ) -> None:
        self.config = config or load_config()
        self.clahe_clip_limit = float(clahe_clip_limit)
        self.clahe_tile_grid_size = clahe_tile_grid_size
        self.gabor_orientation_bins = int(gabor_orientation_bins)
        self.min_mean_coherence = float(min_mean_coherence)
        self.min_valid_freq_coverage = float(min_valid_freq_coverage)
        self.max_upscale_factor = float(max_upscale_factor)
        self.min_scale_factor = float(min_scale_factor)
        self.max_scaled_side_px = int(max_scaled_side_px)

    def _reject(
        self,
        reasons: list[QualityRejectionReason],
        *,
        quality_score: float = 0.0,
        estimated_ppi: float | None = None,
        ppi_source: str = "unknown",
        ridge_spacing_fallback_used: bool = False,
        metadata: dict | None = None,
    ) -> EnhancementResult:
        clamped_score = float(np.clip(quality_score, 0.0, 100.0))
        deduped: list[QualityRejectionReason] = []
        for reason in reasons:
            if reason not in deduped:
                deduped.append(reason)
        return EnhancementResult(
            clahe_gray=None,
            normalized_gray=None,
            orientation_field=None,
            frequency_field=None,
            gabor_enhanced=None,
            scaled_500ppi_gray=None,
            mirrored_applied=False,
            polarity_inverted=False,
            estimated_ppi=estimated_ppi,
            ppi_source=ppi_source,
            ridge_spacing_fallback_used=ridge_spacing_fallback_used,
            quality_score=clamped_score,
            is_acceptable=False,
            rejection_reasons=deduped,
            is_stub=False,
            metadata=metadata or {},
        )

    def enhance(self, capture: CaptureResult) -> EnhancementResult:
        warnings: list[str] = []

        # Refuse to process rejected captures without inventing ridges.
        if not capture.is_acceptable or capture.cropped_bgr is None:
            reasons = list(capture.rejection_reasons) or [QualityRejectionReason.FINGER_NOT_FOUND]
            return self._reject(
                reasons,
                estimated_ppi=capture.estimated_ppi,
                ppi_source=capture.ppi_source,
                metadata={
                    "reason": "Skipped enhancement because upstream capture was rejected.",
                    "warnings": warnings,
                },
            )

        cropped = capture.cropped_bgr
        if (
            not isinstance(cropped, np.ndarray)
            or cropped.dtype != np.uint8
            or cropped.ndim != 3
            or cropped.shape[2] != 3
            or cropped.size == 0
        ):
            return self._reject(
                [QualityRejectionReason.INVALID_IMAGE],
                metadata={"reason": "Invalid cropped_bgr array.", "warnings": warnings},
            )

        h, w = cropped.shape[:2]
        if min(h, w) < 32:
            return self._reject(
                [QualityRejectionReason.LOW_RESOLUTION],
                metadata={
                    "reason": f"Cropped image too small for ridge analysis ({w}x{h}).",
                    "shape": [int(h), int(w)],
                    "warnings": warnings,
                },
            )

        # Foreground mask setup.
        if capture.mask is not None and capture.mask.shape == (h, w):
            fg_mask = capture.mask > 127
            mask_source = "capture_mask"
        else:
            fg_mask = np.ones((h, w), dtype=bool)
            mask_source = "full_image_fallback"

        fg_pixels = int(fg_mask.sum())
        if fg_pixels < max(256, int(0.05 * h * w)):
            return self._reject(
                [QualityRejectionReason.FINGER_NOT_FOUND],
                metadata={
                    "reason": "Foreground mask contains insufficient pixels.",
                    "fg_pixels": fg_pixels,
                    "shape": [int(h), int(w)],
                    "mask_source": mask_source,
                    "warnings": warnings,
                },
            )

        # BGR -> green-biased grayscale conversion.
        raw_gray = bgr_to_green_biased_gray(cropped)
        interior_mask, glare_mask = build_interior_and_glare_masks(raw_gray, fg_mask)
        glare_frac_in_mask = float(glare_mask[fg_mask].mean()) if fg_pixels > 0 else 0.0

        # Stage 3a: Foreground-masked CLAHE.
        clahe_gray, clahe_filled = apply_masked_clahe(
            raw_gray,
            fg_mask,
            clip_limit=self.clahe_clip_limit,
            tile_grid_size=self.clahe_tile_grid_size,
        )

        # Stage 3b: Hong-Wan-Jain local mean/variance normalization (flat-region protected).
        norm_sigma = float(np.clip(min(h, w) * 0.03, 6.0, 14.0))
        normalized_gray, norm_zm, local_std, active_mask = local_normalize_hwj(
            clahe_filled,
            fg_mask,
            glare_mask,
            sigma=norm_sigma,
            target_mean=0.5,
            target_std=0.2,
            min_local_std=6.0,
            active_std_threshold=3.0,
        )

        # Stage 3c: Ridge orientation field [0, pi) + coherence/reliability map.
        tensor_sigma = float(np.clip(min(h, w) * 0.025, 4.5, 9.0))
        orient_smooth_sigma = float(np.clip(min(h, w) * 0.02, 3.5, 7.5))
        orientation_field, reliability = estimate_orientation_field(
            norm_zm,
            fg_mask,
            interior_mask,
            glare_mask,
            active_mask,
            grad_presmooth_sigma=1.0,
            tensor_sigma=tensor_sigma,
            smooth_sigma=orient_smooth_sigma,
        )

        eval_mask = interior_mask & ~glare_mask
        if not np.any(eval_mask):
            eval_mask = fg_mask
        mean_coherence = float(reliability[eval_mask].mean()) if np.any(eval_mask) else 0.0

        base_meta: dict = {
            "warnings": warnings,
            "grayscale_mode": "green_biased_luminance",
            "grayscale_weights_rgb": [0.20, 0.65, 0.15],
            "mask_source": mask_source,
            "shape": [int(h), int(w)],
            "clahe_clip_limit": self.clahe_clip_limit,
            "clahe_tile_grid_size": list(self.clahe_tile_grid_size),
            "mean_coherence": round(mean_coherence, 4),
            "glare_fraction_in_mask": round(glare_frac_in_mask, 4),
        }

        if mean_coherence < self.min_mean_coherence:
            coherence_score = float(np.clip((mean_coherence - 0.15) / 0.70 * 100.0, 0.0, 100.0))
            base_meta["reason"] = (
                f"Insufficient ridge orientation coherence ({mean_coherence:.3f} < "
                f"{self.min_mean_coherence:.3f})."
            )
            return self._reject(
                [QualityRejectionReason.LOW_RIDGE_CLARITY],
                quality_score=coherence_score * 0.4,
                estimated_ppi=capture.estimated_ppi,
                ppi_source=capture.ppi_source,
                metadata=base_meta,
            )

        # Stage 3d: Ridge frequency field (cycles/px) + periodicity gate.
        min_wl = float(self.config.normalization.min_ridge_wavelength_px)
        max_wl = float(self.config.normalization.max_ridge_wavelength_px)
        freq_res = estimate_frequency_field(
            norm_zm,
            orientation_field,
            reliability,
            fg_mask,
            glare_mask,
            min_wl=min_wl,
            max_wl=max_wl,
            min_block_coherence=max(0.24, self.min_mean_coherence),
        )

        min_valid_blocks = (
            min(4, max(2, freq_res.total_fg_block_count // 3))
            if freq_res.total_fg_block_count > 0
            else 1
        )
        base_meta.update(
            {
                "valid_freq_blocks": int(freq_res.valid_block_count),
                "total_fg_blocks": int(freq_res.total_fg_block_count),
                "valid_freq_coverage": round(freq_res.valid_coverage, 4),
                "frequency_window_size_px": int(freq_res.window_size_px),
            }
        )

        if (
            freq_res.valid_block_count < min_valid_blocks
            or freq_res.valid_coverage < self.min_valid_freq_coverage
            or freq_res.valid_wavelengths_px.size == 0
        ):
            base_meta["reason"] = (
                f"Insufficient valid periodic ridge blocks "
                f"({freq_res.valid_block_count}/{freq_res.total_fg_block_count}, "
                f"coverage={freq_res.valid_coverage:.3f})."
            )
            coherence_score = float(np.clip((mean_coherence - 0.15) / 0.70 * 100.0, 0.0, 100.0))
            coverage_score = float(np.clip(freq_res.valid_coverage / 0.85 * 100.0, 0.0, 100.0))
            partial_score = 0.40 * coherence_score + 0.35 * coverage_score
            return self._reject(
                [QualityRejectionReason.LOW_RIDGE_CLARITY],
                quality_score=min(partial_score, self.config.quality.min_enhancement_quality_score - 1.0),
                estimated_ppi=capture.estimated_ppi,
                ppi_source=capture.ppi_source,
                metadata=base_meta,
            )

        median_wl_px = float(np.median(freq_res.valid_wavelengths_px))
        base_meta["median_ridge_wavelength_px"] = round(median_wl_px, 4)

        # Stage 3e: Vectorized oriented Gabor filter bank (masked to white outside).
        gabor_raw_u8, _, used_freq_bands = apply_gabor_filter_bank(
            norm_zm,
            orientation_field,
            freq_res.frequency_field,
            reliability,
            fg_mask,
            glare_mask,
            active_mask,
            num_orientations=self.gabor_orientation_bins,
        )
        base_meta.update(
            {
                "gabor_orientation_bins": self.gabor_orientation_bins,
                "gabor_frequency_bands": used_freq_bands,
            }
        )

        # Stage 3h (before scaling so both gabor_enhanced & scaled_500ppi share polarity):
        # Ensure dark ridges on bright background inside valid ridge pixels only;
        # restore background, glare, inactive, zero-frequency, and low-reliability
        # pixels strictly to white (255) so inversion never creates black blotches.
        masked_out = (
            ~fg_mask
            | glare_mask
            | ~active_mask
            | (freq_res.frequency_field <= 0.0)
            | (reliability <= 0.14)
        )
        polarity_res = normalize_ridge_polarity(
            gabor_raw_u8,
            clahe_filled,
            fg_mask,
            interior_mask,
            glare_mask,
            reliability,
            enabled=bool(self.config.normalization.invert_ridge_polarity_if_needed),
            masked_out=masked_out,
        )
        gabor_enhanced = polarity_res.image
        gabor_enhanced[masked_out] = 255
        base_meta["polarity_stats"] = {
            "inverted": polarity_res.inverted,
            "skewness": polarity_res.skewness,
            "median_minus_mean": polarity_res.median_minus_mean,
            "reason": polarity_res.reason,
        }

        # Honest quality score (0-100) from coherence, valid-frequency coverage, and contrast.
        active_eval = eval_mask & active_mask
        if np.any(active_eval):
            med_local_std = float(np.median(local_std[active_eval]))
        else:
            med_local_std = 0.0
        coherence_score = float(np.clip((mean_coherence - 0.15) / 0.70 * 100.0, 0.0, 100.0))
        coverage_score = float(np.clip(freq_res.valid_coverage / 0.85 * 100.0, 0.0, 100.0))
        contrast_score = float(np.clip((med_local_std - 6.0) / 48.0 * 100.0, 0.0, 100.0))
        glare_penalty = min(20.0, max(0.0, glare_frac_in_mask - 0.02) * 100.0)
        quality_score = float(
            np.clip(
                0.40 * coherence_score + 0.35 * coverage_score + 0.25 * contrast_score - glare_penalty,
                0.0,
                100.0,
            )
        )
        base_meta["quality_components"] = {
            "coherence_score": round(coherence_score, 2),
            "coverage_score": round(coverage_score, 2),
            "contrast_score": round(contrast_score, 2),
            "glare_penalty": round(glare_penalty, 2),
            "median_local_std": round(med_local_std, 2),
        }

        # Stage 3f: 500 PPI scaling.
        target_ppi = float(self.config.normalization.target_ppi)
        expected_wl_500 = float(self.config.normalization.expected_ridge_wavelength_px_at_500ppi)
        base_meta["expected_ridge_wavelength_px_at_500ppi"] = expected_wl_500

        if capture.estimated_ppi is not None and float(capture.estimated_ppi) > 0.0:
            est_ppi = float(capture.estimated_ppi)
            ppi_source = capture.ppi_source if capture.ppi_source else "unknown"
            fallback_used = False
        else:
            # Larger ridge wavelength in pixels means higher optical magnification (higher PPI).
            est_ppi = float((median_wl_px / max(expected_wl_500, 1e-6)) * target_ppi)
            ppi_source = "ridge_spacing_fallback"
            fallback_used = True
            warnings.append(
                "No ruler PPI calibration provided; estimated PPI from median ridge wavelength "
                f"({median_wl_px:.2f} px -> {est_ppi:.1f} PPI, source=ridge_spacing_fallback). "
                "Scale may be inaccurate for non-average ridge pitch."
            )

        base_meta["estimated_ppi"] = round(est_ppi, 2)
        base_meta["ppi_source"] = ppi_source
        base_meta["ridge_spacing_fallback_used"] = fallback_used

        if quality_score < self.config.quality.min_enhancement_quality_score:
            base_meta["reason"] = (
                f"Enhancement quality score ({quality_score:.2f}) below threshold "
                f"({self.config.quality.min_enhancement_quality_score:.2f})."
            )
            return self._reject(
                [QualityRejectionReason.LOW_RIDGE_CLARITY],
                quality_score=quality_score,
                estimated_ppi=est_ppi,
                ppi_source=ppi_source,
                ridge_spacing_fallback_used=fallback_used,
                metadata=base_meta,
            )

        scale = target_ppi / est_ppi
        if scale > self.max_upscale_factor:
            base_meta["scale_factor"] = round(scale, 4)
            base_meta["reason"] = (
                f"Input resolution too low for {int(target_ppi)} PPI scaling "
                f"(estimated_ppi={est_ppi:.1f}, required scale={scale:.2f}x > {self.max_upscale_factor:.2f}x)."
            )
            return self._reject(
                [QualityRejectionReason.LOW_RESOLUTION],
                quality_score=quality_score,
                estimated_ppi=est_ppi,
                ppi_source=ppi_source,
                ridge_spacing_fallback_used=fallback_used,
                metadata=base_meta,
            )
        if scale < self.min_scale_factor:
            warnings.append(
                f"Extreme downscale factor ({scale:.3f}x) clamped to {self.min_scale_factor:.2f}x."
            )
            scale = self.min_scale_factor

        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        if max(new_h, new_w) > self.max_scaled_side_px:
            cap_ratio = self.max_scaled_side_px / float(max(new_h, new_w))
            scale *= cap_ratio
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            warnings.append(
                f"Scaled output capped to max side {self.max_scaled_side_px} px "
                f"(effective scale={scale:.3f}x)."
            )

        if abs(scale - 1.0) < 1e-3:
            scaled_500ppi_gray = gabor_enhanced.copy()
            scaled_mask = fg_mask.copy()
        else:
            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
            scaled_500ppi_gray = cv2.resize(gabor_enhanced, (new_w, new_h), interpolation=interp)
            scaled_mask = (
                cv2.resize(
                    fg_mask.astype(np.uint8),
                    (new_w, new_h),
                    interpolation=cv2.INTER_NEAREST,
                )
                > 0
            )
        scaled_500ppi_gray[~scaled_mask] = 255

        # Stage 3g: Mirroring (contactless -> contact convention).
        mirrored_applied = bool(self.config.normalization.mirror_contactless_to_contact)
        if mirrored_applied:
            scaled_500ppi_gray = cv2.flip(scaled_500ppi_gray, 1)

        base_meta["scale_factor"] = round(scale, 4)
        base_meta["scaled_shape"] = [int(scaled_500ppi_gray.shape[0]), int(scaled_500ppi_gray.shape[1])]
        base_meta["mirrored_applied"] = mirrored_applied

        return EnhancementResult(
            clahe_gray=clahe_gray.astype(np.uint8),
            normalized_gray=np.clip(normalized_gray, 0.0, 1.0).astype(np.float32),
            orientation_field=orientation_field.astype(np.float32),
            frequency_field=np.maximum(freq_res.frequency_field, 0.0).astype(np.float32),
            gabor_enhanced=gabor_enhanced.astype(np.uint8),
            scaled_500ppi_gray=scaled_500ppi_gray.astype(np.uint8),
            mirrored_applied=mirrored_applied,
            polarity_inverted=polarity_res.inverted,
            estimated_ppi=est_ppi,
            ppi_source=ppi_source,
            ridge_spacing_fallback_used=fallback_used,
            quality_score=quality_score,
            is_acceptable=True,
            rejection_reasons=[],
            is_stub=False,
            metadata=base_meta,
        )
