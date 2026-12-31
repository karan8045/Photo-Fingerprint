"""Local FastAPI application for Milestone M2 (Agent 5 owns).

Milestone M2 status:
- Capture QC/segmentation and enhancement/500 PPI scaling are real classical CV stages.
- Minutiae extraction and matching remain a stub returning ``not_implemented`` until M3.

Security invariants:
- Intended to bind to ``127.0.0.1`` only (local research prototype).
- Never logs raw uploaded bytes, decoded images, templates, minutiae, labels, or keys.
- Requires explicit ``consent=true`` before processing or saving any template.
- Enforces max upload size before buffering full payloads.
- Explicitly reports ``liveness_detection_implemented: false`` in responses.
"""

from __future__ import annotations

import base64
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, Field

from photo_fp import LIVENESS_DETECTION_IMPLEMENTED, __milestone__, __version__
from photo_fp.config import AppConfig, load_config
from photo_fp.pipeline import FingerprintPipeline
from photo_fp.schemas import PipelineStatus, QualityRejectionReason, RulerCalibration
from photo_fp.storage import (
    ConsentRequiredError,
    DecryptionError,
    EncryptedTemplateStore,
    StorageError,
    TemplateNotFoundError,
)

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


class CompareRequest(BaseModel):
    template_a_id: str = Field(..., min_length=1, max_length=128)
    template_b_id: str = Field(..., min_length=1, max_length=128)


def _encode_png_data_url(image: np.ndarray | None) -> str | None:
    if image is None:
        return None
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        return None
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _decode_upload_bgr(raw_bytes: bytes) -> np.ndarray | None:
    if not raw_bytes:
        return None
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return decoded


def _parse_optional_ruler(
    ruler_x1: str | None,
    ruler_y1: str | None,
    ruler_x2: str | None,
    ruler_y2: str | None,
    ruler_mm: str | None,
) -> RulerCalibration | None:
    """Parse and strictly validate optional manual 2-point ruler calibration fields."""
    raw_fields: dict[str, str | None] = {
        "ruler_x1": ruler_x1,
        "ruler_y1": ruler_y1,
        "ruler_x2": ruler_x2,
        "ruler_y2": ruler_y2,
        "ruler_mm": ruler_mm,
    }
    cleaned: dict[str, str | None] = {
        k: (v.strip() if isinstance(v, str) and v.strip() != "" else None)
        for k, v in raw_fields.items()
    }
    provided = [k for k, v in cleaned.items() if v is not None]
    if not provided:
        return None

    missing = [k for k, v in cleaned.items() if v is None]
    if missing:
        raise HTTPException(
            status_code=400,
            detail={
                "status": PipelineStatus.REJECTED.value,
                "error": "invalid_ruler_calibration",
                "message": (
                    "Manual ruler calibration requires all five fields "
                    "(ruler_x1, ruler_y1, ruler_x2, ruler_y2, ruler_mm)."
                ),
                "missing_fields": missing,
            },
        )

    parsed: dict[str, float] = {}
    for key, raw_val in cleaned.items():
        assert raw_val is not None
        try:
            num = float(raw_val)
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail={
                    "status": PipelineStatus.REJECTED.value,
                    "error": "invalid_ruler_calibration",
                    "message": f"Invalid numeric value for {key}.",
                },
            ) from exc
        if not math.isfinite(num):
            raise HTTPException(
                status_code=400,
                detail={
                    "status": PipelineStatus.REJECTED.value,
                    "error": "invalid_ruler_calibration",
                    "message": f"Field {key} must be a finite number.",
                },
            )
        parsed[key] = num

    if parsed["ruler_mm"] <= 0.0:
        raise HTTPException(
            status_code=400,
            detail={
                "status": PipelineStatus.REJECTED.value,
                "error": "invalid_ruler_calibration",
                "message": "ruler_mm must be strictly positive (> 0).",
            },
        )

    px_dist = math.hypot(
        parsed["ruler_x2"] - parsed["ruler_x1"],
        parsed["ruler_y2"] - parsed["ruler_y1"],
    )
    if px_dist <= 0.0:
        raise HTTPException(
            status_code=400,
            detail={
                "status": PipelineStatus.REJECTED.value,
                "error": "invalid_ruler_calibration",
                "message": "Ruler points (ruler_x1, ruler_y1) and (ruler_x2, ruler_y2) must have positive pixel distance.",
            },
        )

    ruler = RulerCalibration(
        x1=parsed["ruler_x1"],
        y1=parsed["ruler_y1"],
        x2=parsed["ruler_x2"],
        y2=parsed["ruler_y2"],
        distance_mm=parsed["ruler_mm"],
        source="ruler_manual",
    )
    # Sanity check computed scale is finite.
    if not math.isfinite(ruler.pixels_per_inch()):
        raise HTTPException(
            status_code=400,
            detail={
                "status": PipelineStatus.REJECTED.value,
                "error": "invalid_ruler_calibration",
                "message": "Ruler calibration yielded a non-finite PPI value.",
            },
        )
    return ruler


def _extract_calibration_summary(result: Any) -> tuple[str, float | None, bool]:
    """Safely extract PPI source, estimated PPI, and fallback flag from PipelineResult."""
    enh = getattr(result, "enhancement", None)
    cap = getattr(result, "capture", None)

    ppi_source = "unknown"
    estimated_ppi: float | None = None
    ridge_spacing_fallback_used = False

    if enh is not None:
        enh_source = getattr(enh, "ppi_source", None)
        if enh_source and str(enh_source) != "unknown":
            ppi_source = str(enh_source)
        enh_ppi = getattr(enh, "estimated_ppi", None)
        if enh_ppi is not None:
            enh_ppi_f = float(enh_ppi)
            if math.isfinite(enh_ppi_f):
                estimated_ppi = round(enh_ppi_f, 2)
        ridge_spacing_fallback_used = bool(
            getattr(enh, "ridge_spacing_fallback_used", False)
        )

    if cap is not None:
        if ppi_source == "unknown":
            cap_source = getattr(cap, "ppi_source", None)
            if cap_source:
                ppi_source = str(cap_source)
        if estimated_ppi is None:
            cap_ppi = getattr(cap, "estimated_ppi", None)
            if cap_ppi is not None:
                cap_ppi_f = float(cap_ppi)
                if math.isfinite(cap_ppi_f):
                    estimated_ppi = round(cap_ppi_f, 2)

    return ppi_source, estimated_ppi, ridge_spacing_fallback_used


def create_app(config: AppConfig | None = None) -> FastAPI:
    cfg = config or load_config()
    pipeline = FingerprintPipeline(cfg)

    application = FastAPI(
        title="Photo-Fingerprint Research Prototype",
        version=__version__,
        description=(
            "Local contactless fingerprint extraction and matching prototype (Milestone M2). "
            "Capture QC/segmentation and ridge enhancement/500 PPI scaling are real classical CV stages. "
            "Matching remains a stub returning not_implemented until M3. "
            "No biometric data leaves this machine. Liveness detection is NOT implemented."
        ),
    )

    # DNS-rebinding & security-header hardening for local-only API
    application.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["127.0.0.1", "localhost", "[::1]", "testserver"],
    )

    @application.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response

    def get_store() -> EncryptedTemplateStore:
        return EncryptedTemplateStore(cfg.storage)

    @application.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "milestone": __milestone__,
            "description": (
                "Milestone M2: Capture & Enhancement are real classical CV stages; "
                "Matching is a stub returning not_implemented; liveness detection is NOT implemented."
            ),
            "local_only": True,
            "is_stub": cfg.stub_mode,
            "capture_status": "real_m2",
            "enhancement_status": "real_m2",
            "matching_status": "not_implemented",
            "liveness_detection_implemented": LIVENESS_DETECTION_IMPLEMENTED,
            "encryption_algorithm": cfg.storage.encryption_algorithm,
        }

    @application.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = TEMPLATES_DIR / "index.html"
        if not html_path.is_file():
            raise HTTPException(status_code=500, detail="UI template missing.")
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))

    @application.post("/api/v1/extract")
    async def extract_endpoint(
        file: UploadFile = File(...),
        consent: bool = Form(False),
        label: str | None = Form(None),
        save: bool = Form(True),
        template_id: str | None = Form(None),
        ruler_x1: str | None = Form(None),
        ruler_y1: str | None = Form(None),
        ruler_x2: str | None = Form(None),
        ruler_y2: str | None = Form(None),
        ruler_mm: str | None = Form(None),
    ) -> dict[str, Any]:
        if not consent:
            raise HTTPException(
                status_code=400,
                detail={
                    "status": PipelineStatus.REJECTED.value,
                    "rejection_reasons": [QualityRejectionReason.CONSENT_MISSING.value],
                    "message": "Explicit consent checkbox must be checked before processing.",
                },
            )

        ruler = _parse_optional_ruler(
            ruler_x1=ruler_x1,
            ruler_y1=ruler_y1,
            ruler_x2=ruler_x2,
            ruler_y2=ruler_y2,
            ruler_mm=ruler_mm,
        )

        raw = await file.read(cfg.quality.max_upload_bytes + 1)
        if len(raw) > cfg.quality.max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail={
                    "status": PipelineStatus.REJECTED.value,
                    "rejection_reasons": [QualityRejectionReason.INVALID_IMAGE.value],
                    "message": f"Uploaded file exceeds max allowed size ({cfg.quality.max_upload_bytes} bytes).",
                },
            )

        image_bgr = _decode_upload_bgr(raw)
        result = pipeline.run_extract(
            image_bgr,
            consent_confirmed=True,
            source_finger_label=label.strip() if label and label.strip() else None,
            template_id=template_id.strip() if template_id and template_id.strip() else None,
            ruler=ruler,
        )

        saved_summary = None
        if save and result.template is not None and result.status != PipelineStatus.REJECTED:
            try:
                store = get_store()
                saved_summary = store.save_template(result.template).model_dump()
            except ConsentRequiredError as exc:
                raise HTTPException(status_code=400, detail={"message": str(exc)}) from exc
            except StorageError as exc:
                raise HTTPException(status_code=500, detail={"message": str(exc)}) from exc

        ppi_source, estimated_ppi, ridge_spacing_fallback_used = _extract_calibration_summary(result)

        return {
            "run_id": result.run_id,
            "status": result.status.value,
            "is_stub": result.is_stub,
            "liveness_detection_implemented": result.liveness_detection_implemented,
            "quality_score": round(result.quality_score, 2),
            "ppi_source": ppi_source,
            "estimated_ppi": estimated_ppi,
            "ridge_spacing_fallback_used": ridge_spacing_fallback_used,
            "rejection_reasons": [r.value for r in result.rejection_reasons],
            "template_id": result.template.template_id if result.template else None,
            "minutiae_count": len(result.template.minutiae) if result.template else 0,
            "extraction_backend": result.template.extraction_backend if result.template else None,
            "saved": saved_summary,
            "stages": [
                {
                    "name": stage.name,
                    "description": stage.description,
                    "status": stage.status.value,
                    "image_role": stage.image_role,
                    "metadata": stage.metadata,
                    "preview_data_url": _encode_png_data_url(stage.image),
                }
                for stage in result.stages
            ],
        }

    @application.get("/api/v1/templates")
    def list_templates_endpoint() -> dict[str, Any]:
        store = get_store()
        items = [summary.model_dump() for summary in store.list_templates()]
        return {
            "count": len(items),
            "templates": items,
            "encryption_algorithm": cfg.storage.encryption_algorithm,
            "liveness_detection_implemented": LIVENESS_DETECTION_IMPLEMENTED,
        }

    @application.post("/api/v1/compare")
    def compare_endpoint(body: CompareRequest) -> dict[str, Any]:
        store = get_store()
        try:
            tpl_a = store.load_template(body.template_a_id)
            tpl_b = store.load_template(body.template_b_id)
        except TemplateNotFoundError as exc:
            raise HTTPException(status_code=404, detail={"message": str(exc)}) from exc
        except DecryptionError as exc:
            raise HTTPException(status_code=500, detail={"message": str(exc)}) from exc
        except StorageError as exc:
            raise HTTPException(status_code=400, detail={"message": str(exc)}) from exc

        match = pipeline.compare_templates(tpl_a, tpl_b)
        return match.model_dump()

    @application.delete("/api/v1/templates/{template_id}")
    def delete_template_endpoint(template_id: str) -> dict[str, Any]:
        store = get_store()
        try:
            deleted = store.delete_template(template_id)
        except StorageError as exc:
            raise HTTPException(status_code=400, detail={"message": str(exc)}) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail={"message": f"Template not found: {template_id}"})
        return {"template_id": template_id, "deleted": True}

    return application


app = create_app()
