"""Local CLI runner for Photo-Fingerprint (Agent 1 - Architect).

Commands:
- ``extract``: run Stages 2 -> 3 -> 4 on a local image (or ``--synthetic-test-pattern``
  for M1 non-biometric smoke testing) and optionally store the encrypted template.
- ``compare``: decrypt two stored templates in memory and compare them.
- ``list``: list non-biometric metadata summaries of encrypted templates.
- ``delete``: delete an encrypted template from local storage.

SECURITY: Never logs raw image bytes, minutiae arrays, source labels, or keys.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from photo_fp.config import load_config
from photo_fp.pipeline import FingerprintPipeline
from photo_fp.schemas import PipelineStatus, RulerCalibration
from photo_fp.storage import EncryptedTemplateStore, StorageError, TemplateNotFoundError

SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def make_synthetic_test_pattern(width: int = 480, height: int = 640) -> np.ndarray:
    """Create a clearly non-biometric synthetic stripe pattern for M1 smoke tests.

    NOTE: This is NOT a fingerprint and is never meant to resemble a real finger.
    It provides a sharp, well-exposed uint8 BGR image so the M1 stub pipeline
    can be exercised without storing any biometric photo in the repository.
    """
    yy, xx = np.mgrid[0:height, 0:width]
    wave = 127.5 + 85.0 * np.sin((yy * 0.14) + 2.5 * np.sin(xx * 0.02))
    gray = np.clip(wave, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    # Slight neutral vignette outside a centered oval so mask stubs see foreground vs background
    cx, cy = width / 2.0, height / 2.0
    rx, ry = width * 0.36, height * 0.40
    outside = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) > 1.0
    bgr[outside] = (25, 25, 25)
    return bgr


def _load_image_bgr(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to decode image file: {path}")
    return image


def _parse_ruler_arg(raw: str | None) -> RulerCalibration | None:
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 5:
        raise ValueError("--ruler must be formatted as x1,y1,x2,y2,distance_mm")
    x1, y1, x2, y2, mm = (float(p) for p in parts)
    return RulerCalibration(x1=x1, y1=y1, x2=x2, y2=y2, distance_mm=mm, source="ruler_manual")


def _load_ruler_map(path: Path | None) -> dict[str, RulerCalibration]:
    if path is None or not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    out: dict[str, RulerCalibration] = {}
    for key, val in data.items():
        if not isinstance(val, dict):
            continue
        if "p1" in val and "p2" in val and "mm" in val:
            x1, y1 = float(val["p1"][0]), float(val["p1"][1])
            x2, y2 = float(val["p2"][0]), float(val["p2"][1])
            mm = float(val["mm"])
        elif all(k in val for k in ("x1", "y1", "x2", "y2", "mm")):
            x1, y1, x2, y2, mm = (
                float(val["x1"]),
                float(val["y1"]),
                float(val["x2"]),
                float(val["y2"]),
                float(val["mm"]),
            )
        else:
            continue
        out[str(key)] = RulerCalibration(
            x1=x1, y1=y1, x2=x2, y2=y2, distance_mm=mm, source="ruler_manual"
        )
    return out


def _fit_panel(image: np.ndarray | None, width: int, height: int, label: str, placeholder: str) -> np.ndarray:
    """Render a stage image (or placeholder text) into a uniform BGR panel with header."""
    header_h = 34
    panel = np.full((height + header_h, width, 3), 24, dtype=np.uint8)
    cv2.putText(panel, label, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (235, 240, 245), 1, cv2.LINE_AA)
    body = panel[header_h:, :]
    if image is None or image.size == 0:
        cv2.putText(body, placeholder, (14, height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (160, 170, 185), 1, cv2.LINE_AA)
        return panel
    bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
    ih, iw = bgr.shape[:2]
    scale = min((width - 8) / max(iw, 1), (height - 8) / max(ih, 1))
    nw = max(1, int(round(iw * scale)))
    nh = max(1, int(round(ih * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(bgr, (nw, nh), interpolation=interp)
    y0 = (height - nh) // 2
    x0 = (width - nw) // 2
    body[y0 : y0 + nh, x0 : x0 + nw] = resized
    return panel


def _save_m2_composite(
    out_path: Path,
    sample_name: str,
    original_bgr: np.ndarray,
    result: object,
) -> None:
    """Save side-by-side Original | Mask | Crop | Enhanced (500 PPI) composite PNG."""
    pw, ph = 360, 420
    cap = result.capture
    enh = result.enhancement
    mask = cap.mask if cap is not None else None
    crop = cap.cropped_bgr if cap is not None else None
    enhanced = enh.scaled_500ppi_gray if enh is not None else None

    p_orig = _fit_panel(original_bgr, pw, ph, "1. Original", "n/a")
    p_mask = _fit_panel(mask, pw, ph, "2. Finger Mask", "no mask")
    p_crop = _fit_panel(crop, pw, ph, "3. Aligned Crop", "rejected / no crop")
    p_enh = _fit_panel(
        enhanced,
        pw,
        ph,
        "4. Enhanced (500 PPI)",
        "REJECTED - no ridges invented" if enh is None or not enh.is_acceptable else "n/a",
    )
    row = np.hstack([p_orig, p_mask, p_crop, p_enh])

    banner_h = 62
    banner = np.full((banner_h, row.shape[1], 3), 16, dtype=np.uint8)
    rejected = result.status == PipelineStatus.REJECTED
    color = (80, 90, 235) if rejected else (90, 210, 120)
    status_txt = "REJECTED" if rejected else "ACCEPTED (M2)"
    reasons_txt = ", ".join(r.value for r in result.rejection_reasons) if result.rejection_reasons else "none"
    ppi_val = enh.estimated_ppi if (enh is not None and enh.estimated_ppi is not None) else (cap.estimated_ppi if cap is not None else None)
    ppi_src = enh.ppi_source if (enh is not None and enh.ppi_source != "unknown") else (cap.ppi_source if cap is not None else "unknown")
    ppi_txt = f"{ppi_val:.1f} PPI ({ppi_src})" if ppi_val is not None else f"n/a ({ppi_src})"
    if enh is not None and enh.ridge_spacing_fallback_used:
        ppi_txt += " [FALLBACK]"

    line1 = f"{sample_name}  |  {status_txt}  |  Quality: {result.quality_score:.1f}/100  |  Scale: {ppi_txt}"
    line2 = f"Reasons: {reasons_txt}  |  Matching: not_implemented (M3)  |  Liveness: NOT implemented"
    cv2.putText(banner, line1, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 1, cv2.LINE_AA)
    cv2.putText(banner, line2, (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (205, 210, 220), 1, cv2.LINE_AA)

    composite = np.vstack([banner, row])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_path), composite)
    if not ok:
        raise IOError(f"Failed to write composite image to {out_path}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="photo-fp",
        description="Local contactless fingerprint research prototype (M2: Capture & Enhancement; Matching stub).",
    )
    parser.add_argument(
        "--template-dir",
        type=Path,
        default=None,
        help="Override encrypted template storage directory.",
    )
    parser.add_argument(
        "--key-file",
        type=Path,
        default=None,
        help="Override local untracked 0600 AES-256 key file path.",
    )
    parser.add_argument(
        "--stub",
        action="store_true",
        help="Force M1 stub capture/enhancement processors instead of real M2 stages.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_extract = sub.add_parser("extract", help="Run extraction pipeline on a local image or synthetic test pattern.")
    src_group = p_extract.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--image", type=Path, help="Path to local consented finger photo.")
    src_group.add_argument(
        "--synthetic-test-pattern",
        action="store_true",
        help="Use a generated non-biometric test pattern (no image file required).",
    )
    p_extract.add_argument("--consent", action="store_true", help="Confirm explicit user consent for processing.")
    p_extract.add_argument("--label", type=str, default=None, help="Optional non-PII label (stored encrypted only).")
    p_extract.add_argument("--template-id", type=str, default=None, help="Optional template ID override.")
    p_extract.add_argument(
        "--ruler",
        type=str,
        default=None,
        help="Optional manual ruler calibration as x1,y1,x2,y2,distance_mm.",
    )
    p_extract.add_argument("--save", action="store_true", help="Encrypt and persist resulting template.")

    p_batch = sub.add_parser(
        "batch-m2",
        help="Process all consented sample photos in a folder and save mask/crop/enhanced side-by-side composites.",
    )
    p_batch.add_argument("--input-dir", type=Path, default=Path("data/samples"), help="Directory of finger photos.")
    p_batch.add_argument("--output-dir", type=Path, default=Path("data/m2_outputs"), help="Directory for composites.")
    p_batch.add_argument(
        "--ruler-points",
        type=Path,
        default=Path("data/samples/ruler_points.json"),
        help="Optional JSON mapping filename/stem to {p1:[x1,y1], p2:[x2,y2], mm:<float>}.",
    )
    p_batch.add_argument("--consent", action="store_true", help="Confirm explicit user consent for all sample photos.")

    p_compare = sub.add_parser("compare", help="Compare two stored encrypted templates.")
    p_compare.add_argument("template_a", type=str, help="First template ID.")
    p_compare.add_argument("template_b", type=str, help="Second template ID.")

    sub.add_parser("list", help="List stored encrypted template metadata (no biometric data).")

    p_delete = sub.add_parser("delete", help="Delete an encrypted template by ID.")
    p_delete.add_argument("template_id", type=str, help="Template ID to delete.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    config = load_config(
        template_dir=args.template_dir,
        key_file_path=args.key_file,
        stub_mode=True if args.stub else None,
    )
    pipeline = FingerprintPipeline(config)

    try:
        if args.command == "extract":
            if args.synthetic_test_pattern:
                image_bgr = make_synthetic_test_pattern()
            else:
                image_bgr = _load_image_bgr(args.image)

            ruler = _parse_ruler_arg(args.ruler)
            result = pipeline.run_extract(
                image_bgr,
                consent_confirmed=bool(args.consent),
                source_finger_label=args.label,
                template_id=args.template_id,
                ruler=ruler,
            )

            saved_summary = None
            if args.save and result.template is not None and result.status != PipelineStatus.REJECTED:
                store = EncryptedTemplateStore(config.storage)
                saved_summary = store.save_template(result.template).model_dump()

            enh = result.enhancement
            cap = result.capture
            payload = {
                "run_id": result.run_id,
                "status": result.status.value,
                "is_stub": result.is_stub,
                "liveness_detection_implemented": result.liveness_detection_implemented,
                "quality_score": round(result.quality_score, 2),
                "rejection_reasons": [r.value for r in result.rejection_reasons],
                "estimated_ppi": (
                    round(enh.estimated_ppi, 2)
                    if enh is not None and enh.estimated_ppi is not None
                    else round(cap.estimated_ppi, 2)
                    if cap is not None and cap.estimated_ppi is not None
                    else None
                ),
                "ppi_source": (
                    enh.ppi_source
                    if enh is not None and enh.ppi_source != "unknown"
                    else cap.ppi_source if cap is not None else "unknown"
                ),
                "ridge_spacing_fallback_used": bool(enh.ridge_spacing_fallback_used) if enh is not None else False,
                "stages": [
                    {
                        "name": s.name,
                        "status": s.status.value,
                        "has_image": s.image is not None,
                        "metadata": s.metadata,
                    }
                    for s in result.stages
                ],
                "template_id": result.template.template_id if result.template else None,
                "minutiae_count": len(result.template.minutiae) if result.template else 0,
                "saved": saved_summary,
            }
            print(json.dumps(payload, indent=2))
            return 0 if result.status != PipelineStatus.REJECTED else 2

        if args.command == "batch-m2":
            if not args.consent:
                print(json.dumps({"error": "consent_missing", "message": "Pass --consent to process sample photos."}))
                return 2
            input_dir: Path = args.input_dir
            output_dir: Path = args.output_dir
            if not input_dir.is_dir():
                print(
                    json.dumps(
                        {
                            "error": "input_dir_missing",
                            "message": f"Sample directory not found: {input_dir}",
                            "processed": 0,
                        },
                        indent=2,
                    )
                )
                return 1

            ruler_map = _load_ruler_map(args.ruler_points)
            files = sorted(
                p for p in input_dir.iterdir()
                if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS
            )
            results = []
            accepted_count = 0
            rejected_count = 0
            for path in files:
                image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
                ruler = ruler_map.get(path.name) or ruler_map.get(path.stem)
                res = pipeline.run_extract(
                    image_bgr,
                    consent_confirmed=True,
                    source_finger_label=path.stem,
                    ruler=ruler,
                )
                composite_path = output_dir / f"{path.stem}_m2_composite.png"
                if image_bgr is not None:
                    _save_m2_composite(composite_path, path.name, image_bgr, res)

                if res.status == PipelineStatus.REJECTED:
                    rejected_count += 1
                else:
                    accepted_count += 1

                cap = res.capture
                enh = res.enhancement
                results.append(
                    {
                        "file": path.name,
                        "status": res.status.value,
                        "quality_score": round(res.quality_score, 2),
                        "rejection_reasons": [r.value for r in res.rejection_reasons],
                        "blur_variance": round(cap.blur_variance, 2) if cap is not None else None,
                        "glare_fraction": round(cap.glare_fraction, 4) if cap is not None else None,
                        "mean_brightness": round(cap.mean_brightness, 2) if cap is not None else None,
                        "segmentation_method": cap.metadata.get("segmentation_method") if cap is not None else None,
                        "estimated_ppi": (
                            round(enh.estimated_ppi, 2)
                            if enh is not None and enh.estimated_ppi is not None
                            else round(cap.estimated_ppi, 2)
                            if cap is not None and cap.estimated_ppi is not None
                            else None
                        ),
                        "ppi_source": (
                            enh.ppi_source
                            if enh is not None and enh.ppi_source != "unknown"
                            else cap.ppi_source if cap is not None else "unknown"
                        ),
                        "ridge_spacing_fallback_used": bool(enh.ridge_spacing_fallback_used) if enh is not None else False,
                        "warnings": enh.metadata.get("warnings", []) if enh is not None else [],
                        "composite_path": str(composite_path) if image_bgr is not None else None,
                    }
                )

            output_dir.mkdir(parents=True, exist_ok=True)
            report = {
                "input_dir": str(input_dir),
                "output_dir": str(output_dir),
                "total": len(files),
                "accepted": accepted_count,
                "rejected": rejected_count,
                "liveness_detection_implemented": False,
                "matching_status": "not_implemented",
                "samples": results,
            }
            summary_path = output_dir / "summary.json"
            summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps(report, indent=2))
            return 0

        if args.command == "compare":
            store = EncryptedTemplateStore(config.storage)
            tpl_a = store.load_template(args.template_a)
            tpl_b = store.load_template(args.template_b)
            match = pipeline.compare_templates(tpl_a, tpl_b)
            print(json.dumps(match.model_dump(), indent=2))
            return 0

        if args.command == "list":
            store = EncryptedTemplateStore(config.storage)
            summaries = [s.model_dump() for s in store.list_templates()]
            print(json.dumps({"count": len(summaries), "templates": summaries}, indent=2))
            return 0

        if args.command == "delete":
            store = EncryptedTemplateStore(config.storage)
            deleted = store.delete_template(args.template_id)
            print(json.dumps({"template_id": args.template_id, "deleted": deleted}, indent=2))
            return 0 if deleted else 1

    except TemplateNotFoundError as exc:
        print(json.dumps({"error": "not_found", "message": str(exc)}), file=sys.stderr)
        return 1
    except (StorageError, FileNotFoundError, ValueError) as exc:
        print(json.dumps({"error": "error", "message": str(exc)}), file=sys.stderr)
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
