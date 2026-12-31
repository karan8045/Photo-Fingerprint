"""End-to-end extraction pipeline orchestrator (Agent 1 - Architect).

Coordinates:
  Stage 2: Capture QC, Finger Segmentation, Alignment   (photo_fp.capture)
  Stage 3: Normalization, Orientation, Frequency, Gabor (photo_fp.enhancement)
  Stage 4: Minutiae Extraction                          (photo_fp.features)

Short-circuit guarantee:
If Stage 2 or Stage 3 rejects the input quality, downstream stages MUST NOT run
and no template is fabricated.
"""

from __future__ import annotations

import uuid

import numpy as np

from photo_fp.capture.service import CaptureProcessorService, StubCaptureProcessor
from photo_fp.config import AppConfig, load_config
from photo_fp.enhancement.service import EnhancementProcessorService, StubEnhancementProcessor
from photo_fp.features.service import StubFeatureExtractor, StubTemplateMatcher
from photo_fp.schemas import (
    CaptureProcessor,
    EnhancementProcessor,
    FeatureExtractor,
    FingerprintTemplate,
    MatchResult,
    PipelineResult,
    PipelineStatus,
    QualityRejectionReason,
    RulerCalibration,
    StageArtifact,
    StageStatus,
    TemplateMatcher,
)


def _orientation_to_preview(orientation_field: np.ndarray | None) -> np.ndarray | None:
    """Convert float32 [0, pi) orientation map to uint8 grayscale for inspection."""
    if orientation_field is None:
        return None
    scaled = np.clip((orientation_field / np.pi) * 255.0, 0.0, 255.0)
    return scaled.astype(np.uint8)


def _frequency_to_preview(frequency_field: np.ndarray | None) -> np.ndarray | None:
    """Convert float32 frequency field to uint8 grayscale for inspection."""
    if frequency_field is None:
        return None
    fmin = float(np.min(frequency_field))
    fmax = float(np.max(frequency_field))
    if fmax - fmin < 1e-6:
        return np.zeros_like(frequency_field, dtype=np.uint8)
    scaled = ((frequency_field - fmin) / (fmax - fmin)) * 255.0
    return np.clip(scaled, 0.0, 255.0).astype(np.uint8)


def _normalized_to_preview(normalized_gray: np.ndarray | None) -> np.ndarray | None:
    if normalized_gray is None:
        return None
    return np.clip(normalized_gray * 255.0, 0.0, 255.0).astype(np.uint8)


class FingerprintPipeline:
    """Orchestrates Stages 2 -> 3 -> 4 via strict protocol interfaces."""

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        capture: CaptureProcessor | None = None,
        enhancement: EnhancementProcessor | None = None,
        extractor: FeatureExtractor | None = None,
        matcher: TemplateMatcher | None = None,
    ) -> None:
        self.config = config or load_config()
        if capture is not None:
            self.capture: CaptureProcessor = capture
        elif self.config.stub_mode:
            self.capture = StubCaptureProcessor(self.config)
        else:
            self.capture = CaptureProcessorService(self.config)

        if enhancement is not None:
            self.enhancement: EnhancementProcessor = enhancement
        elif self.config.stub_mode:
            self.enhancement = StubEnhancementProcessor(self.config)
        else:
            self.enhancement = EnhancementProcessorService(self.config)

        self.extractor: FeatureExtractor = extractor or StubFeatureExtractor(self.config)
        self.matcher: TemplateMatcher = matcher or StubTemplateMatcher(self.config)

    def run_extract(
        self,
        image_bgr: np.ndarray | None,
        *,
        consent_confirmed: bool,
        source_finger_label: str | None = None,
        template_id: str | None = None,
        ruler: RulerCalibration | None = None,
    ) -> PipelineResult:
        """Run Stages 2 -> 3 -> 4 and return full inspectable stage outputs."""
        run_id = uuid.uuid4().hex
        stages: list[StageArtifact] = []

        if not consent_confirmed:
            stages.append(
                StageArtifact(
                    name="consent_gate",
                    description="Explicit user consent check before biometric processing.",
                    status=StageStatus.REJECTED,
                    metadata={"rejection_reasons": [QualityRejectionReason.CONSENT_MISSING.value]},
                )
            )
            return PipelineResult(
                run_id=run_id,
                status=PipelineStatus.REJECTED,
                rejection_reasons=[QualityRejectionReason.CONSENT_MISSING],
                quality_score=0.0,
                stages=stages,
                is_stub=self.config.stub_mode,
                liveness_detection_implemented=False,
            )

        if (
            image_bgr is None
            or not isinstance(image_bgr, np.ndarray)
            or image_bgr.dtype != np.uint8
            or image_bgr.ndim != 3
            or image_bgr.shape[2] != 3
            or image_bgr.size == 0
        ):
            stages.append(
                StageArtifact(
                    name="input_validation",
                    description="Validates decoded BGR uint8 image tensor (H, W, 3).",
                    status=StageStatus.REJECTED,
                    metadata={"rejection_reasons": [QualityRejectionReason.INVALID_IMAGE.value]},
                )
            )
            return PipelineResult(
                run_id=run_id,
                status=PipelineStatus.REJECTED,
                rejection_reasons=[QualityRejectionReason.INVALID_IMAGE],
                quality_score=0.0,
                stages=stages,
                is_stub=self.config.stub_mode,
                liveness_detection_implemented=False,
            )

        # ---- Stage 2: Capture QC & Segmentation ----
        capture_res = self.capture.process(image_bgr, ruler=ruler)
        cap_status = (
            StageStatus.REJECTED
            if not capture_res.is_acceptable
            else StageStatus.STUB if capture_res.is_stub else StageStatus.OK
        )
        stages.append(
            StageArtifact(
                name="stage_2_capture_qc",
                description=(
                    "Image quality check, finger mask segmentation, alignment, and ruler PPI calibration."
                ),
                status=cap_status,
                image=capture_res.cropped_bgr,
                image_role="cropped_bgr",
                metadata={
                    "blur_variance": round(capture_res.blur_variance, 2),
                    "glare_fraction": round(capture_res.glare_fraction, 4),
                    "mean_brightness": round(capture_res.mean_brightness, 2),
                    "underexposed_fraction": round(capture_res.underexposed_fraction, 4),
                    "overexposed_fraction": round(capture_res.overexposed_fraction, 4),
                    "quality_score": round(capture_res.quality_score, 2),
                    "rotation_angle_deg": round(capture_res.rotation_angle_deg, 2),
                    "estimated_ppi": round(capture_res.estimated_ppi, 2) if capture_res.estimated_ppi is not None else None,
                    "ppi_source": capture_res.ppi_source,
                    "segmentation_method": capture_res.metadata.get("segmentation_method"),
                    "is_acceptable": capture_res.is_acceptable,
                    "rejection_reasons": [r.value for r in capture_res.rejection_reasons],
                    "is_stub": capture_res.is_stub,
                },
            )
        )
        if capture_res.mask is not None:
            stages.append(
                StageArtifact(
                    name="stage_2_finger_mask",
                    description="Binary finger segmentation mask (uint8, 0/255).",
                    status=cap_status,
                    image=capture_res.mask,
                    image_role="mask",
                    metadata={"is_stub": capture_res.is_stub},
                )
            )

        if not capture_res.is_acceptable:
            return PipelineResult(
                run_id=run_id,
                status=PipelineStatus.REJECTED,
                rejection_reasons=list(capture_res.rejection_reasons),
                quality_score=capture_res.quality_score,
                stages=stages,
                capture=capture_res,
                is_stub=capture_res.is_stub,
                liveness_detection_implemented=False,
            )

        # ---- Stage 3: Enhancement ----
        enh_res = self.enhancement.enhance(capture_res)
        enh_status = (
            StageStatus.REJECTED
            if not enh_res.is_acceptable
            else StageStatus.STUB if enh_res.is_stub else StageStatus.OK
        )
        stages.extend(
            [
                StageArtifact(
                    name="stage_3_clahe",
                    description="CLAHE contrast-limited grayscale stage.",
                    status=enh_status,
                    image=enh_res.clahe_gray,
                    image_role="clahe_gray",
                    metadata={"is_stub": enh_res.is_stub},
                ),
                StageArtifact(
                    name="stage_3_normalized",
                    description="Normalized ridge intensity preview (float32 mapped to uint8).",
                    status=enh_status,
                    image=_normalized_to_preview(enh_res.normalized_gray),
                    image_role="normalized_gray",
                    metadata={"is_stub": enh_res.is_stub},
                ),
                StageArtifact(
                    name="stage_3_orientation_field",
                    description="Ridge orientation field preview [0, pi) mapped to [0, 255].",
                    status=enh_status,
                    image=_orientation_to_preview(enh_res.orientation_field),
                    image_role="orientation_field",
                    metadata={"is_stub": enh_res.is_stub},
                ),
                StageArtifact(
                    name="stage_3_frequency_field",
                    description="Ridge frequency field preview.",
                    status=enh_status,
                    image=_frequency_to_preview(enh_res.frequency_field),
                    image_role="frequency_field",
                    metadata={"is_stub": enh_res.is_stub},
                ),
                StageArtifact(
                    name="stage_3_gabor_enhanced",
                    description="Gabor-filtered ridge enhancement output.",
                    status=enh_status,
                    image=enh_res.gabor_enhanced,
                    image_role="gabor_enhanced",
                    metadata={
                        "mirrored_applied": enh_res.mirrored_applied,
                        "polarity_inverted": enh_res.polarity_inverted,
                        "quality_score": round(enh_res.quality_score, 2),
                        "is_acceptable": enh_res.is_acceptable,
                        "rejection_reasons": [r.value for r in enh_res.rejection_reasons],
                        "is_stub": enh_res.is_stub,
                    },
                ),
                StageArtifact(
                    name="stage_3_scaled_500ppi",
                    description="Rescaled 500 PPI grayscale representation for feature extraction.",
                    status=enh_status,
                    image=enh_res.scaled_500ppi_gray,
                    image_role="scaled_500ppi_gray",
                    metadata={
                        "target_ppi": self.config.normalization.target_ppi,
                        "estimated_ppi": round(enh_res.estimated_ppi, 2) if enh_res.estimated_ppi is not None else None,
                        "ppi_source": enh_res.ppi_source,
                        "ridge_spacing_fallback_used": enh_res.ridge_spacing_fallback_used,
                        "warnings": enh_res.metadata.get("warnings", []),
                        "is_stub": enh_res.is_stub,
                    },
                ),
            ]
        )

        if not enh_res.is_acceptable:
            return PipelineResult(
                run_id=run_id,
                status=PipelineStatus.REJECTED,
                rejection_reasons=list(enh_res.rejection_reasons),
                quality_score=enh_res.quality_score,
                stages=stages,
                capture=capture_res,
                enhancement=enh_res,
                is_stub=capture_res.is_stub or enh_res.is_stub,
                liveness_detection_implemented=False,
            )

        # ---- Stage 4: Minutiae Extraction ----
        template, feat_rejections = self.extractor.extract(
            enh_res,
            consent_confirmed=consent_confirmed,
            source_finger_label=source_finger_label,
            template_id=template_id,
        )
        if template is None or feat_rejections:
            reasons = feat_rejections or [QualityRejectionReason.INSUFFICIENT_MINUTIAE]
            stages.append(
                StageArtifact(
                    name="stage_4_minutiae_extraction",
                    description="Minutiae extraction rejected due to insufficient features or quality.",
                    status=StageStatus.REJECTED,
                    metadata={"rejection_reasons": [r.value for r in reasons]},
                )
            )
            return PipelineResult(
                run_id=run_id,
                status=PipelineStatus.REJECTED,
                rejection_reasons=reasons,
                quality_score=enh_res.quality_score,
                stages=stages,
                capture=capture_res,
                enhancement=enh_res,
                is_stub=capture_res.is_stub or enh_res.is_stub,
                liveness_detection_implemented=False,
            )

        is_stub = capture_res.is_stub or enh_res.is_stub or template.is_stub
        stages.append(
            StageArtifact(
                name="stage_4_minutiae_extraction",
                description="Minutiae template extraction (M1/M2 stub emits clearly labeled synthetic points; real extraction in M3).",
                status=StageStatus.STUB if template.is_stub else StageStatus.OK,
                metadata={
                    "template_id": template.template_id,
                    "minutiae_count": len(template.minutiae),
                    "ppi": template.ppi,
                    "width": template.width,
                    "height": template.height,
                    "extraction_backend": template.extraction_backend,
                    "liveness_verified": template.liveness_verified,
                    "is_stub": template.is_stub,
                },
            )
        )

        # In M2, Capture & Enhancement are real (is_stub=False) while Stage 4 remains a stub.
        # Pipeline status is OK when Stages 2 & 3 are real and accepted; individual stages &
        # top-level is_stub still flag whether any stub stage ran.
        overall_status = (
            PipelineStatus.STUB
            if (capture_res.is_stub or enh_res.is_stub)
            else PipelineStatus.OK
        )
        return PipelineResult(
            run_id=run_id,
            status=overall_status,
            rejection_reasons=[],
            quality_score=enh_res.quality_score if not enh_res.is_stub else template.quality_score,
            stages=stages,
            capture=capture_res,
            enhancement=enh_res,
            template=template,
            is_stub=is_stub,
            liveness_detection_implemented=False,
        )

    def compare_templates(
        self,
        template_a: FingerprintTemplate,
        template_b: FingerprintTemplate,
    ) -> MatchResult:
        """Compare two extracted templates using the configured matcher backend."""
        return self.matcher.compare(template_a, template_b)
