"""Stage 2: Capture QC, Finger Segmentation, Alignment, and Calibration (Agent 2).

Exports:
- ``CaptureProcessorService``: real M2 classical OpenCV/NumPy/SciPy processor (``is_stub=False``).
- ``StubCaptureProcessor``: M1 placeholder stub retained for backwards compatibility.
- ``detect_ruler_scale_auto``: conservative metric ruler tick detector (returns ``None`` when uncertain).
"""

from __future__ import annotations

import cv2
import numpy as np

from photo_fp.capture.calibration import detect_ruler_scale_auto, resolve_ruler_calibration
from photo_fp.capture.quality import compute_quality_metrics, evaluate_quality_gates
from photo_fp.capture.segmentation import (
    align_and_crop_finger,
    detect_multi_finger_or_hand,
    segment_finger,
)
from photo_fp.config import AppConfig, load_config
from photo_fp.schemas import CaptureResult, QualityRejectionReason, RulerCalibration


def _is_valid_bgr_image(image_bgr: object) -> bool:
    return (
        isinstance(image_bgr, np.ndarray)
        and image_bgr.dtype == np.uint8
        and image_bgr.ndim == 3
        and image_bgr.shape[2] == 3
        and image_bgr.shape[0] > 0
        and image_bgr.shape[1] > 0
        and image_bgr.size > 0
    )


class CaptureProcessorService:
    """Real M2 implementation of ``CaptureProcessor`` (``is_stub=False``)."""

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        enable_auto_ruler: bool = True,
    ) -> None:
        self.config = config or load_config()
        self.enable_auto_ruler = enable_auto_ruler

    def process(
        self,
        image_bgr: np.ndarray,
        *,
        ruler: RulerCalibration | None = None,
    ) -> CaptureResult:
        """Assess image quality inside the finger mask, segment, align, and calibrate PPI."""
        if not _is_valid_bgr_image(image_bgr):
            return CaptureResult(
                blur_variance=0.0,
                glare_fraction=1.0,
                mean_brightness=0.0,
                underexposed_fraction=1.0,
                overexposed_fraction=0.0,
                quality_score=0.0,
                is_acceptable=False,
                rejection_reasons=[QualityRejectionReason.INVALID_IMAGE],
                mask=None,
                cropped_bgr=None,
                rotation_angle_deg=0.0,
                estimated_ppi=None,
                ppi_source="unknown",
                is_stub=False,
                metadata={
                    "segmentation_method": "none",
                    "error": "Expected non-empty uint8 BGR ndarray with shape (H, W, 3).",
                },
            )

        h, w = image_bgr.shape[:2]
        q = self.config.quality
        norm = self.config.normalization

        # 1. Segment finger region (excluding background and thin straight ruler bars)
        seg = segment_finger(image_bgr)
        finger_found = seg.mask is not None

        # 2. Ruler-based PPI calibration (rigid rotation & crop preserve PPI exactly)
        estimated_ppi, ppi_source, cal_meta = resolve_ruler_calibration(
            ruler,
            image_bgr,
            finger_mask=seg.mask,
            enable_auto=self.enable_auto_ruler,
        )

        # 3. Rigid principal-axis alignment & distal fingertip ROI crop
        cropped_bgr: np.ndarray | None = None
        cropped_mask: np.ndarray | None = None
        rotation_angle_deg = 0.0
        cropped_shape: tuple[int, int] | None = None
        align_meta: dict[str, object] = {}

        if seg.mask is not None:
            aligned = align_and_crop_finger(image_bgr, seg.mask)
            cropped_bgr = aligned.cropped_bgr
            cropped_mask = aligned.cropped_mask
            rotation_angle_deg = aligned.rotation_angle_deg
            cropped_shape = (int(cropped_bgr.shape[0]), int(cropped_bgr.shape[1]))
            align_meta = dict(aligned.metadata)

        # 4. Quality metrics (primary metrics measured inside finger mask when available)
        metrics = compute_quality_metrics(
            image_bgr,
            mask=seg.mask,
            cropped_shape=cropped_shape,
        )

        # 5. Quality rejection gates
        is_acceptable, score, reasons = evaluate_quality_gates(
            metrics,
            finger_found=finger_found,
            q=q,
            norm=norm,
        )

        # 5b. Single-finger geometry gate (reject multi-finger or whole-hand photos)
        multi_meta: dict[str, object] = {}
        if cropped_mask is not None:
            multi_meta = detect_multi_finger_or_hand(cropped_mask)
            if multi_meta.get("is_multi_finger_or_hand"):
                if QualityRejectionReason.MULTIPLE_FINGERS_OR_HAND not in reasons:
                    reasons.append(QualityRejectionReason.MULTIPLE_FINGERS_OR_HAND)
                is_acceptable = False
                score = min(score, 25.0)

        metadata = {
            "input_shape": [int(h), int(w), 3],
            "cropped_shape": [int(cropped_shape[0]), int(cropped_shape[1]), 3]
            if cropped_shape is not None
            else None,
            "finger_found": finger_found,
            "segmentation_method": seg.method,
            "finger_area_fraction": round(seg.area_fraction, 4),
            "finger_solidity": round(seg.solidity, 4),
            "finger_aspect_ratio": round(seg.aspect_ratio, 3),
            "excluded_ruler_like_components": seg.excluded_ruler_like_components,
            **seg.metadata,
            **align_meta,
            **multi_meta,
            **metrics.metadata,
            **cal_meta,
        }

        return CaptureResult(
            blur_variance=metrics.blur_variance,
            glare_fraction=metrics.glare_fraction,
            mean_brightness=metrics.mean_brightness,
            underexposed_fraction=metrics.underexposed_fraction,
            overexposed_fraction=metrics.overexposed_fraction,
            quality_score=score,
            is_acceptable=is_acceptable,
            rejection_reasons=reasons,
            mask=cropped_mask if is_acceptable else None,
            cropped_bgr=cropped_bgr if is_acceptable else None,
            rotation_angle_deg=rotation_angle_deg,
            estimated_ppi=estimated_ppi,
            ppi_source=ppi_source,
            is_stub=False,
            metadata=metadata,
        )


class StubCaptureProcessor:
    """M1 stub implementation of ``CaptureProcessor`` (kept for backwards compatibility)."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or load_config()

    def process(
        self,
        image_bgr: np.ndarray,
        *,
        ruler: RulerCalibration | None = None,
    ) -> CaptureResult:
        del ruler
        q = self.config.quality
        if not _is_valid_bgr_image(image_bgr):
            return CaptureResult(
                blur_variance=0.0,
                glare_fraction=1.0,
                mean_brightness=0.0,
                underexposed_fraction=1.0,
                overexposed_fraction=0.0,
                quality_score=0.0,
                is_acceptable=False,
                rejection_reasons=[QualityRejectionReason.INVALID_IMAGE],
                is_stub=True,
                metadata={"stub_note": "M1 stub rejected invalid image array."},
            )

        h, w = image_bgr.shape[:2]
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

        blur_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        mean_brightness = float(np.mean(gray))
        underexposed_fraction = float(np.mean(gray <= 20))
        overexposed_fraction = float(np.mean(gray >= 245))
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        glare_mask = (hsv[:, :, 2] >= 245) & (hsv[:, :, 1] <= 35)
        glare_fraction = float(np.mean(glare_mask))

        reasons: list[QualityRejectionReason] = []
        if w < q.min_image_width or h < q.min_image_height:
            reasons.append(QualityRejectionReason.LOW_RESOLUTION)
        if blur_variance < q.min_blur_variance:
            reasons.append(QualityRejectionReason.BLUR_EXCESSIVE)
        if mean_brightness < q.min_mean_brightness or underexposed_fraction > q.max_underexposed_fraction:
            reasons.append(QualityRejectionReason.EXPOSURE_TOO_DARK)
        if mean_brightness > q.max_mean_brightness or overexposed_fraction > q.max_overexposed_fraction:
            reasons.append(QualityRejectionReason.EXPOSURE_TOO_BRIGHT)
        if glare_fraction > q.max_glare_fraction:
            reasons.append(QualityRejectionReason.GLARE_EXCESSIVE)

        score = 100.0
        if blur_variance < q.min_blur_variance:
            score -= min(45.0, (q.min_blur_variance - blur_variance) / max(q.min_blur_variance, 1.0) * 45.0)
        if glare_fraction > q.max_glare_fraction:
            score -= min(35.0, (glare_fraction - q.max_glare_fraction) * 200.0)
        if mean_brightness < q.min_mean_brightness:
            score -= min(35.0, (q.min_mean_brightness - mean_brightness) * 1.0)
        if mean_brightness > q.max_mean_brightness:
            score -= min(35.0, (mean_brightness - q.max_mean_brightness) * 1.0)
        if w < q.min_image_width or h < q.min_image_height:
            score -= 35.0
        score = float(np.clip(score, 0.0, 100.0))

        is_acceptable = (len(reasons) == 0) and (score >= q.min_capture_quality_score)
        if not is_acceptable and not reasons:
            reasons.append(QualityRejectionReason.LOW_RIDGE_CLARITY)

        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(
            mask,
            center=(w // 2, h // 2),
            axes=(max(1, int(w * 0.36)), max(1, int(h * 0.40))),
            angle=0,
            startAngle=0,
            endAngle=360,
            color=255,
            thickness=-1,
        )

        cropped_bgr = image_bgr.copy() if is_acceptable else None

        return CaptureResult(
            blur_variance=blur_variance,
            glare_fraction=glare_fraction,
            mean_brightness=mean_brightness,
            underexposed_fraction=underexposed_fraction,
            overexposed_fraction=overexposed_fraction,
            quality_score=score,
            is_acceptable=is_acceptable,
            rejection_reasons=reasons,
            mask=mask if is_acceptable else None,
            cropped_bgr=cropped_bgr,
            rotation_angle_deg=0.0,
            estimated_ppi=None,
            is_stub=True,
            metadata={
                "input_shape": [int(h), int(w), 3],
                "stub_note": "M1 STUB: elliptical placeholder mask, no real finger segmentation/alignment yet.",
            },
        )


__all__ = [
    "CaptureProcessorService",
    "StubCaptureProcessor",
    "detect_ruler_scale_auto",
]
