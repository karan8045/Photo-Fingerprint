"""Shared data schemas, rejection codes, and module protocols (Agent 1 - Architect).

This module is the single source of truth for interfaces shared between:
- Agent 2: ``photo_fp.capture``
- Agent 3: ``photo_fp.enhancement``
- Agent 4: ``photo_fp.features``
- Agent 5: ``photo_fp.api``
- Agent 6: ``photo_fp.evaluation`` and ``tests/``
- Agent 7: ``docs/SECURITY.md``

Array conventions (strictly enforced across stages):
- Raw input image: ``np.ndarray``, dtype ``uint8``, shape ``(H, W, 3)``, BGR order (OpenCV).
- Segmentation mask: ``np.ndarray``, dtype ``uint8``, shape ``(H, W)``, values ``{0, 255}``.
- Grayscale stages (CLAHE, Gabor, 500 PPI): ``np.ndarray``, dtype ``uint8``, shape ``(H, W)``.
- Normalized grayscale: ``np.ndarray``, dtype ``float32``, shape ``(H, W)``, range ``[0.0, 1.0]``.
- Orientation field: ``np.ndarray``, dtype ``float32``, shape ``(H, W)``, radians in ``[0.0, pi)``.
- Frequency field: ``np.ndarray``, dtype ``float32``, shape ``(H, W)``, cycles per pixel ``>= 0.0``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator


TEMPLATE_SCHEMA_VERSION = "1.0.0"
ENVELOPE_SCHEMA_VERSION = "1.0.0"


class QualityRejectionReason(str, Enum):
    """Explicit quality gate rejection codes.

    When quality is insufficient, stages MUST return ``is_acceptable=False``
    along with one or more of these codes instead of fabricating ridges.
    """

    BLUR_EXCESSIVE = "BLUR_EXCESSIVE"
    GLARE_EXCESSIVE = "GLARE_EXCESSIVE"
    EXPOSURE_TOO_DARK = "EXPOSURE_TOO_DARK"
    EXPOSURE_TOO_BRIGHT = "EXPOSURE_TOO_BRIGHT"
    FINGER_NOT_FOUND = "FINGER_NOT_FOUND"
    MULTIPLE_FINGERS_OR_HAND = "MULTIPLE_FINGERS_OR_HAND"
    LOW_RESOLUTION = "LOW_RESOLUTION"
    LOW_RIDGE_CLARITY = "LOW_RIDGE_CLARITY"
    INVALID_IMAGE = "INVALID_IMAGE"
    CONSENT_MISSING = "CONSENT_MISSING"
    INSUFFICIENT_MINUTIAE = "INSUFFICIENT_MINUTIAE"


class StageStatus(str, Enum):
    OK = "ok"
    REJECTED = "rejected"
    STUB = "stub"


class PipelineStatus(str, Enum):
    OK = "ok"
    REJECTED = "rejected"
    STUB = "stub"


class MinutiaType(str, Enum):
    ENDING = "ending"
    BIFURCATION = "bifurcation"


class MatchDecision(str, Enum):
    MATCH = "match"
    NO_MATCH = "no_match"
    INCONCLUSIVE = "inconclusive"
    NOT_IMPLEMENTED = "not_implemented"


# -----------------------------------------------------------------------------
# Pipeline stage dataclasses (in-memory, may hold numpy arrays)
# -----------------------------------------------------------------------------


@dataclass
class StageArtifact:
    """Single inspectable stage output for CLI/UI transparency."""

    name: str
    description: str
    status: StageStatus
    metadata: dict[str, Any] = field(default_factory=dict)
    image: np.ndarray | None = None
    image_role: str = "generic"


@dataclass
class RulerCalibration:
    """Manual or detected two-point ruler scale calibration."""

    x1: float
    y1: float
    x2: float
    y2: float
    distance_mm: float
    source: Literal["ruler_manual", "ruler_auto"] = "ruler_manual"

    def pixels_per_inch(self) -> float:
        px = math.hypot(self.x2 - self.x1, self.y2 - self.y1)
        if px <= 0.0 or self.distance_mm <= 0.0:
            raise ValueError("Ruler calibration requires positive pixel span and distance_mm.")
        return (px / self.distance_mm) * 25.4


@dataclass
class CaptureResult:
    """Output of Stage 2 (Capture QC, Finger Segmentation, Alignment)."""

    blur_variance: float
    glare_fraction: float
    mean_brightness: float
    underexposed_fraction: float
    overexposed_fraction: float
    quality_score: float
    is_acceptable: bool
    rejection_reasons: list[QualityRejectionReason] = field(default_factory=list)
    mask: np.ndarray | None = None
    cropped_bgr: np.ndarray | None = None
    rotation_angle_deg: float = 0.0
    estimated_ppi: float | None = None
    ppi_source: str = "unknown"
    is_stub: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not (0.0 <= self.quality_score <= 100.0):
            raise ValueError(f"quality_score must be in [0, 100], got {self.quality_score}")
        if self.mask is not None and (self.mask.dtype != np.uint8 or self.mask.ndim != 2):
            raise ValueError(
                f"mask must be uint8 (H, W), got dtype={self.mask.dtype}, shape={self.mask.shape}"
            )
        if self.cropped_bgr is not None and (
            self.cropped_bgr.dtype != np.uint8
            or self.cropped_bgr.ndim != 3
            or self.cropped_bgr.shape[2] != 3
        ):
            raise ValueError(
                "cropped_bgr must be uint8 (H, W, 3), "
                f"got dtype={self.cropped_bgr.dtype}, shape={self.cropped_bgr.shape}"
            )


@dataclass
class EnhancementResult:
    """Output of Stage 3 (Normalization, Orientation, Frequency, Gabor, 500 PPI)."""

    clahe_gray: np.ndarray | None = None
    normalized_gray: np.ndarray | None = None
    orientation_field: np.ndarray | None = None
    frequency_field: np.ndarray | None = None
    gabor_enhanced: np.ndarray | None = None
    scaled_500ppi_gray: np.ndarray | None = None
    mirrored_applied: bool = False
    polarity_inverted: bool = False
    estimated_ppi: float | None = None
    ppi_source: str = "unknown"
    ridge_spacing_fallback_used: bool = False
    quality_score: float = 0.0
    is_acceptable: bool = False
    rejection_reasons: list[QualityRejectionReason] = field(default_factory=list)
    is_stub: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not (0.0 <= self.quality_score <= 100.0):
            raise ValueError(f"quality_score must be in [0, 100], got {self.quality_score}")
        for name in ("clahe_gray", "gabor_enhanced", "scaled_500ppi_gray"):
            arr = getattr(self, name)
            if arr is not None and (arr.dtype != np.uint8 or arr.ndim != 2):
                raise ValueError(f"{name} must be uint8 (H, W), got dtype={arr.dtype}, shape={arr.shape}")
        for name in ("normalized_gray", "orientation_field", "frequency_field"):
            arr = getattr(self, name)
            if arr is not None and (arr.dtype != np.float32 or arr.ndim != 2):
                raise ValueError(f"{name} must be float32 (H, W), got dtype={arr.dtype}, shape={arr.shape}")


# -----------------------------------------------------------------------------
# Serializable Pydantic schemas (templates, matching, storage envelope)
# -----------------------------------------------------------------------------


class Minutia(BaseModel):
    """Single fingerprint minutia point in 500 PPI template coordinates."""

    model_config = ConfigDict(extra="forbid")

    x: float = Field(..., ge=0.0, description="Horizontal coordinate in pixels (500 PPI)")
    y: float = Field(..., ge=0.0, description="Vertical coordinate in pixels (500 PPI)")
    angle_rad: float = Field(..., ge=0.0, lt=2.0 * math.pi, description="Direction in radians [0, 2*pi)")
    minutia_type: MinutiaType
    quality: float = Field(..., ge=0.0, le=1.0, description="Confidence score [0, 1]")


class FingerprintTemplate(BaseModel):
    """Canonical internal minutiae template schema.

    SECURITY: Never log or commit serialized instances of this model.
    Persist only via ``EncryptedTemplateStore`` (AES-256-GCM).
    """

    model_config = ConfigDict(extra="forbid")

    template_id: str = Field(..., min_length=1, max_length=128)
    schema_version: str = Field(default=TEMPLATE_SCHEMA_VERSION)
    created_at_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    source_finger_label: str | None = Field(
        default=None,
        max_length=64,
        description="Optional non-PII label (e.g. 'right_index_sample_1')",
    )
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    ppi: int = Field(default=500, gt=0)
    mirrored: bool = Field(
        default=True,
        description="True when contactless photo was mirrored to match contact orientation",
    )
    quality_score: float = Field(..., ge=0.0, le=100.0)
    minutiae: list[Minutia] = Field(default_factory=list)
    extraction_backend: str = Field(..., min_length=1, max_length=128)
    consent_confirmed: bool = Field(
        ...,
        description="Must be True before persisting to encrypted storage",
    )
    is_stub: bool = Field(default=True)
    liveness_verified: Literal[False] = Field(
        default=False,
        description="Anti-spoofing / liveness detection is NOT implemented yet.",
    )

    @field_validator("template_id")
    @classmethod
    def validate_template_id(cls, value: str) -> str:
        allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_")
        if not set(value).issubset(allowed):
            raise ValueError("template_id may contain only ASCII alphanumerics, '-', and '_'")
        return value


class TemplateSummary(BaseModel):
    """Non-biometric metadata summary safe for template listing endpoints."""

    model_config = ConfigDict(extra="forbid")

    template_id: str
    created_at_utc: str
    consent_confirmed: bool
    algorithm: str
    envelope_version: str
    key_id: str


class EncryptedTemplateEnvelope(BaseModel):
    """Versioned on-disk JSON envelope for AES-256-GCM encrypted templates.

    Biometric contents (minutiae, dimensions, quality, source label) exist
    exclusively inside ``ciphertext_b64``.
    """

    model_config = ConfigDict(extra="forbid")

    envelope_version: str = Field(default=ENVELOPE_SCHEMA_VERSION)
    algorithm: Literal["AES-256-GCM"] = "AES-256-GCM"
    template_id: str
    created_at_utc: str
    consent_confirmed: Literal[True] = True
    key_id: str = Field(..., min_length=8, max_length=64)
    nonce_b64: str
    aad_b64: str
    ciphertext_b64: str


class MatchResult(BaseModel):
    """Result of comparing two fingerprint templates."""

    model_config = ConfigDict(extra="forbid")

    template_a_id: str
    template_b_id: str
    score: float
    normalized_score: float = Field(..., ge=0.0, le=1.0)
    decision: MatchDecision
    threshold: float = Field(..., ge=0.0, le=1.0)
    matcher_backend: str
    matched_pairs: int = Field(..., ge=0)
    is_stub: bool = Field(default=True)
    notes: str | None = None


@dataclass
class PipelineResult:
    """Complete result returned by the end-to-end extraction pipeline."""

    run_id: str
    status: PipelineStatus
    rejection_reasons: list[QualityRejectionReason] = field(default_factory=list)
    quality_score: float = 0.0
    stages: list[StageArtifact] = field(default_factory=list)
    capture: CaptureResult | None = None
    enhancement: EnhancementResult | None = None
    template: FingerprintTemplate | None = None
    is_stub: bool = True
    liveness_detection_implemented: bool = False


# -----------------------------------------------------------------------------
# Stage Interface Protocols (owned by Agent 1, implemented by Agents 2, 3, 4)
# -----------------------------------------------------------------------------


@runtime_checkable
class CaptureProcessor(Protocol):
    """Stage 2 interface implemented by Agent 2 (``photo_fp.capture.service``)."""

    def process(
        self,
        image_bgr: np.ndarray,
        *,
        ruler: RulerCalibration | None = None,
    ) -> CaptureResult:
        """Assess quality, segment finger, normalize orientation."""
        ...


@runtime_checkable
class EnhancementProcessor(Protocol):
    """Stage 3 interface implemented by Agent 3 (``photo_fp.enhancement.service``)."""

    def enhance(self, capture: CaptureResult) -> EnhancementResult:
        """Normalize ridges, estimate orientation/frequency, apply Gabor & scale to 500 PPI."""
        ...


@runtime_checkable
class FeatureExtractor(Protocol):
    """Stage 4 extraction interface implemented by Agent 4 (``photo_fp.features.service``)."""

    def extract(
        self,
        enhancement: EnhancementResult,
        *,
        consent_confirmed: bool,
        source_finger_label: str | None = None,
        template_id: str | None = None,
    ) -> tuple[FingerprintTemplate | None, list[QualityRejectionReason]]:
        """Extract a ``FingerprintTemplate`` or return rejection reasons."""
        ...


@runtime_checkable
class TemplateMatcher(Protocol):
    """Stage 4 matching interface implemented by Agent 4 (``photo_fp.features.service``)."""

    def compare(
        self,
        template_a: FingerprintTemplate,
        template_b: FingerprintTemplate,
    ) -> MatchResult:
        """Compare two templates and return a ``MatchResult``."""
        ...


@runtime_checkable
class TemplateStore(Protocol):
    """Encrypted persistence interface implemented by Agent 1 (``photo_fp.storage``)."""

    def save_template(self, template: FingerprintTemplate) -> TemplateSummary:
        ...

    def load_template(self, template_id: str) -> FingerprintTemplate:
        ...

    def list_templates(self) -> list[TemplateSummary]:
        ...

    def delete_template(self, template_id: str) -> bool:
        ...
