"""M1/M2 STUB for Stage 4: Minutiae Extraction & Matching (Agent 4 owns).

IMPORTANT (M1/M2 STUB):
- Does NOT extract real biometric minutiae or perform real biometric matching.
- ``StubFeatureExtractor`` emits clearly labeled deterministic placeholder
  minutiae strictly derived from image hash so storage/API/UI contracts can be
  exercised end-to-end before M3.
- ``StubTemplateMatcher`` NEVER returns ``match``, ``no_match``, or
  ``inconclusive``. It always returns ``MatchDecision.NOT_IMPLEMENTED`` with
  zero scores and ``matched_pairs=0`` until M3 real matching (SourceAFIS Java
  CLI) is implemented.
"""

from __future__ import annotations

import hashlib
import math
import uuid

from photo_fp.config import AppConfig, load_config
from photo_fp.schemas import (
    EnhancementResult,
    FingerprintTemplate,
    MatchDecision,
    MatchResult,
    Minutia,
    MinutiaType,
    QualityRejectionReason,
)


class StubFeatureExtractor:
    """M1/M2 stub implementation of ``FeatureExtractor``."""

    BACKEND_NAME = "stub_no_real_minutiae"

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or load_config()

    def extract(
        self,
        enhancement: EnhancementResult,
        *,
        consent_confirmed: bool,
        source_finger_label: str | None = None,
        template_id: str | None = None,
    ) -> tuple[FingerprintTemplate | None, list[QualityRejectionReason]]:
        if not consent_confirmed:
            return None, [QualityRejectionReason.CONSENT_MISSING]

        if not enhancement.is_acceptable or enhancement.scaled_500ppi_gray is None:
            reasons = list(enhancement.rejection_reasons) or [QualityRejectionReason.LOW_RIDGE_CLARITY]
            return None, reasons

        img = enhancement.scaled_500ppi_gray
        h, w = int(img.shape[0]), int(img.shape[1])

        # Deterministic synthetic placeholder points derived only from image hash (NOT real ridges!)
        digest = hashlib.sha256(img.tobytes()).digest()
        count = max(self.config.quality.min_minutiae_count, 12)
        minutiae: list[Minutia] = []
        for i in range(count):
            b0 = digest[(i * 3) % len(digest)]
            b1 = digest[(i * 3 + 1) % len(digest)]
            b2 = digest[(i * 3 + 2) % len(digest)]
            x = round((0.15 + 0.70 * (b0 / 255.0)) * max(w - 1, 1), 2)
            y = round((0.15 + 0.70 * (b1 / 255.0)) * max(h - 1, 1), 2)
            angle = round(((b2 / 256.0) * 2.0 * math.pi), 4)
            angle = min(angle, 2.0 * math.pi - 1e-4)
            m_type = MinutiaType.ENDING if (i % 2 == 0) else MinutiaType.BIFURCATION
            minutiae.append(
                Minutia(
                    x=x,
                    y=y,
                    angle_rad=angle,
                    minutia_type=m_type,
                    quality=0.5,
                )
            )

        resolved_id = template_id or f"tpl_{uuid.uuid4().hex[:16]}"
        template = FingerprintTemplate(
            template_id=resolved_id,
            source_finger_label=source_finger_label,
            width=w,
            height=h,
            ppi=self.config.normalization.target_ppi,
            mirrored=enhancement.mirrored_applied,
            quality_score=float(enhancement.quality_score),
            minutiae=minutiae,
            extraction_backend=self.BACKEND_NAME,
            consent_confirmed=True,
            is_stub=True,
            liveness_verified=False,
        )
        return template, []


class StubTemplateMatcher:
    """M1/M2 stub implementation of ``TemplateMatcher``.

    Never returns ``match``, ``no_match``, or ``inconclusive``. Always returns
    ``MatchDecision.NOT_IMPLEMENTED`` with zero scores until M3 real matching
    (SourceAFIS Java CLI) is implemented.
    """

    BACKEND_NAME = "stub_matcher_not_implemented"

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or load_config()

    def compare(
        self,
        template_a: FingerprintTemplate,
        template_b: FingerprintTemplate,
    ) -> MatchResult:
        return MatchResult(
            template_a_id=template_a.template_id,
            template_b_id=template_b.template_id,
            score=0.0,
            normalized_score=0.0,
            decision=MatchDecision.NOT_IMPLEMENTED,
            threshold=self.config.matcher.default_match_threshold,
            matcher_backend=self.BACKEND_NAME,
            matched_pairs=0,
            is_stub=True,
            notes=(
                "M3 real matching (SourceAFIS Java CLI) is not implemented yet. "
                "Stub matcher never returns match, no_match, or inconclusive."
            ),
        )
