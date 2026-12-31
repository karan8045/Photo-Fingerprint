"""M2 integration & verification tests (Capture & Enhancement real, Matching stub)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from photo_fp.api.app import create_app
from photo_fp.cli import main as cli_main
from photo_fp.config import AppConfig, StorageConfig
from photo_fp.pipeline import FingerprintPipeline
from photo_fp.schemas import (
    MatchDecision,
    PipelineStatus,
    QualityRejectionReason,
    RulerCalibration,
)


def _make_m2_config(tmp_path: Path) -> AppConfig:
    return AppConfig(
        storage=StorageConfig(
            template_dir=tmp_path / "templates",
            key_file_path=tmp_path / "keys" / "m2.key",
        ),
        stub_mode=False,
    )


def _make_synthetic_finger_photo(
    width: int = 640,
    height: int = 720,
    *,
    wavelength_px: float = 9.0,
    angle_deg: float = 18.0,
    blur_ksize: int = 0,
    flat_no_ridges: bool = False,
    dark_factor: float = 1.0,
    add_glare: bool = False,
) -> np.ndarray:
    """Create a synthetic rotated skin-toned finger-like patch with curved ridges."""
    bg = np.full((height, width, 3), (38, 42, 48), dtype=np.uint8)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cx, cy = width / 2.0, height / 2.0
    dx = xx - cx
    dy = yy - cy

    theta = math.radians(angle_deg)
    rx = dx * math.cos(theta) + dy * math.sin(theta)
    ry = -dx * math.sin(theta) + dy * math.cos(theta)

    # Elongated rounded finger mask
    finger = ((rx / 120.0) ** 2 + (ry / 230.0) ** 2) <= 1.0

    # Curved whorl/arch-like ridge pattern (no real biometric data)
    if flat_no_ridges:
        ridge_val = np.zeros_like(rx)
    else:
        dist = np.sqrt((rx * 1.05) ** 2 + ((ry + 40.0) * 0.72) ** 2)
        ridge_val = np.cos(2.0 * np.pi * dist / float(wavelength_px))

    # Skin-like BGR base color (B=122, G=150, R=192)
    base_b = np.clip(122.0 + 34.0 * ridge_val, 0, 255) * dark_factor
    base_g = np.clip(150.0 + 40.0 * ridge_val, 0, 255) * dark_factor
    base_r = np.clip(192.0 + 38.0 * ridge_val, 0, 255) * dark_factor

    img = bg.copy()
    img[finger, 0] = np.clip(base_b[finger], 0, 255).astype(np.uint8)
    img[finger, 1] = np.clip(base_g[finger], 0, 255).astype(np.uint8)
    img[finger, 2] = np.clip(base_r[finger], 0, 255).astype(np.uint8)

    if add_glare:
        glare = ((rx) ** 2 + (ry) ** 2) <= (65.0**2)
        img[glare] = (255, 255, 255)

    if blur_ksize >= 3:
        img = cv2.GaussianBlur(img, (blur_ksize, blur_ksize), 0)

    return img


def _encode_png(img_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img_bgr)
    assert ok
    return buf.tobytes()


def test_m2_pipeline_with_manual_ruler(tmp_path: Path) -> None:
    pipeline = FingerprintPipeline(_make_m2_config(tmp_path))
    img = _make_synthetic_finger_photo(wavelength_px=8.0, angle_deg=16.0)
    ruler = RulerCalibration(x1=60.0, y1=100.0, x2=60.0, y2=415.0, distance_mm=20.0, source="ruler_manual")
    expected_ppi = ruler.pixels_per_inch()  # ~400.05 PPI

    res = pipeline.run_extract(img, consent_confirmed=True, ruler=ruler, template_id="m2_ruler_1")
    assert res.status == PipelineStatus.OK
    assert res.capture is not None and res.capture.is_stub is False
    assert res.capture.ppi_source == "ruler_manual"
    assert res.capture.estimated_ppi == pytest.approx(expected_ppi, rel=1e-3)

    assert res.enhancement is not None and res.enhancement.is_stub is False
    assert res.enhancement.ppi_source == "ruler_manual"
    assert res.enhancement.ridge_spacing_fallback_used is False
    assert res.enhancement.scaled_500ppi_gray is not None
    assert res.enhancement.scaled_500ppi_gray.dtype == np.uint8

    # Matching MUST still return not_implemented in M2
    assert res.template is not None and res.template.is_stub is True
    match = pipeline.compare_templates(res.template, res.template)
    assert match.decision == MatchDecision.NOT_IMPLEMENTED
    assert match.score == 0.0


def test_m2_pipeline_ridge_spacing_fallback_flagged(tmp_path: Path) -> None:
    pipeline = FingerprintPipeline(_make_m2_config(tmp_path))
    img = _make_synthetic_finger_photo(wavelength_px=8.0, angle_deg=10.0)

    res = pipeline.run_extract(img, consent_confirmed=True)
    assert res.status == PipelineStatus.OK
    assert res.enhancement is not None
    assert res.enhancement.ppi_source == "ridge_spacing_fallback"
    assert res.enhancement.ridge_spacing_fallback_used is True
    assert res.enhancement.estimated_ppi is not None
    assert res.enhancement.metadata.get("warnings")


def test_m2_rejections_never_invent_ridges(tmp_path: Path) -> None:
    pipeline = FingerprintPipeline(_make_m2_config(tmp_path))

    # Blurry finger
    res_blur = pipeline.run_extract(_make_synthetic_finger_photo(blur_ksize=21), consent_confirmed=True)
    assert res_blur.status == PipelineStatus.REJECTED
    assert QualityRejectionReason.BLUR_EXCESSIVE in res_blur.rejection_reasons
    assert res_blur.enhancement is None

    # Dark finger
    res_dark = pipeline.run_extract(_make_synthetic_finger_photo(dark_factor=0.12), consent_confirmed=True)
    assert res_dark.status == PipelineStatus.REJECTED
    assert QualityRejectionReason.EXPOSURE_TOO_DARK in res_dark.rejection_reasons
    assert res_dark.enhancement is None

    # Glare finger
    res_glare = pipeline.run_extract(_make_synthetic_finger_photo(add_glare=True), consent_confirmed=True)
    assert res_glare.status == PipelineStatus.REJECTED
    assert QualityRejectionReason.GLARE_EXCESSIVE in res_glare.rejection_reasons
    assert res_glare.enhancement is None

    # Flat no-ridge finger -> rejected cleanly (no template, no invented ridges)
    res_flat = pipeline.run_extract(_make_synthetic_finger_photo(flat_no_ridges=True), consent_confirmed=True)
    assert res_flat.status == PipelineStatus.REJECTED
    assert res_flat.template is None
    assert res_flat.enhancement is None

    # Random white-noise skin finger (passes blur & skin mask) -> Stage 3 rejects LOW_RIDGE_CLARITY
    rng = np.random.default_rng(42)
    noisy_img = _make_synthetic_finger_photo(flat_no_ridges=True)
    skin_region = noisy_img[:, :, 2] > 100
    noise = rng.normal(0.0, 18.0, size=noisy_img.shape)
    noisy_img[skin_region] = np.clip(noisy_img[skin_region].astype(np.float32) + noise[skin_region], 0, 255).astype(np.uint8)
    res_noise = pipeline.run_extract(noisy_img, consent_confirmed=True)
    assert res_noise.status == PipelineStatus.REJECTED
    assert res_noise.template is None
    assert any(
        r in res_noise.rejection_reasons
        for r in (QualityRejectionReason.FINGER_NOT_FOUND, QualityRejectionReason.LOW_RIDGE_CLARITY)
    )


def test_m2_api_ruler_and_fallback_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PHOTO_FP_KEY_B64", raising=False)
    client = TestClient(create_app(_make_m2_config(tmp_path)))
    png_bytes = _encode_png(_make_synthetic_finger_photo(wavelength_px=8.5))

    # With manual ruler calibration
    r_cal = client.post(
        "/api/v1/extract",
        files={"file": ("finger.png", png_bytes, "image/png")},
        data={
            "consent": "true",
            "save": "false",
            "ruler_x1": "50",
            "ruler_y1": "100",
            "ruler_x2": "50",
            "ruler_y2": "400",
            "ruler_mm": "20",
        },
    )
    assert r_cal.status_code == 200
    body_cal = r_cal.json()
    assert body_cal["status"] == "ok"
    assert body_cal["ppi_source"] == "ruler_manual"
    assert body_cal["ridge_spacing_fallback_used"] is False
    assert body_cal["estimated_ppi"] == pytest.approx(381.0, abs=0.2)

    # Without ruler -> ridge spacing fallback flagged
    r_fb = client.post(
        "/api/v1/extract",
        files={"file": ("finger.png", png_bytes, "image/png")},
        data={"consent": "true", "save": "false"},
    )
    assert r_fb.status_code == 200
    body_fb = r_fb.json()
    assert body_fb["status"] == "ok"
    assert body_fb["ppi_source"] == "ridge_spacing_fallback"
    assert body_fb["ridge_spacing_fallback_used"] is True


def test_m2_batch_cli_composites(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    in_dir = tmp_path / "samples"
    out_dir = tmp_path / "m2_outputs"
    in_dir.mkdir()

    cv2.imwrite(str(in_dir / "index_01.png"), _make_synthetic_finger_photo(wavelength_px=8.5))
    cv2.imwrite(str(in_dir / "index_02_blur.png"), _make_synthetic_finger_photo(blur_ksize=21))
    cv2.imwrite(str(in_dir / "index_03_dark.png"), _make_synthetic_finger_photo(dark_factor=0.12))

    ruler_json = in_dir / "ruler_points.json"
    ruler_json.write_text(
        json.dumps({"index_01.png": {"p1": [40, 100], "p2": [40, 415], "mm": 20.0}}),
        encoding="utf-8",
    )

    rc = cli_main(
        [
            "batch-m2",
            "--input-dir",
            str(in_dir),
            "--output-dir",
            str(out_dir),
            "--ruler-points",
            str(ruler_json),
            "--consent",
        ]
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["total"] == 3
    assert report["accepted"] == 1
    assert report["rejected"] == 2
    assert report["matching_status"] == "not_implemented"
    assert report["liveness_detection_implemented"] is False

    for item in report["samples"]:
        comp = Path(item["composite_path"])
        assert comp.is_file()
        assert comp.stat().st_size > 1000
    assert (out_dir / "summary.json").is_file()


def test_m2_ridge_spacing_fallback_ppi_and_output_size(tmp_path: Path) -> None:
    """Fix #1: known macro ridge spacing must yield higher PPI and downscaled output."""
    pipeline = FingerprintPipeline(_make_m2_config(tmp_path))
    # Construct crisp horizontal ridges with exact 18.0 px wavelength (2x wider than 9.0 px at 500 PPI)
    h, w = 540, 420
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    finger = (((xx - w / 2.0) / 140.0) ** 2 + ((yy - h / 2.0) / 210.0) ** 2) <= 1.0
    ridge = np.tanh(3.5 * np.cos(2.0 * np.pi * yy / 18.0))

    img = np.full((h, w, 3), (38, 42, 48), dtype=np.uint8)
    img[finger, 0] = np.clip(122.0 + 36.0 * ridge[finger], 0, 255).astype(np.uint8)
    img[finger, 1] = np.clip(150.0 + 42.0 * ridge[finger], 0, 255).astype(np.uint8)
    img[finger, 2] = np.clip(192.0 + 40.0 * ridge[finger], 0, 255).astype(np.uint8)

    res = pipeline.run_extract(img, consent_confirmed=True)
    assert res.status == PipelineStatus.OK
    assert res.capture is not None and res.capture.cropped_bgr is not None
    assert res.enhancement is not None and res.enhancement.scaled_500ppi_gray is not None

    enh = res.enhancement
    assert enh.ppi_source == "ridge_spacing_fallback"
    assert enh.ridge_spacing_fallback_used is True

    # 18.0 px wavelength vs 9.0 px expected at 500 PPI -> ~1000 PPI (scale ~0.5x)
    assert 900.0 <= enh.estimated_ppi <= 1100.0

    ch, cw = res.capture.cropped_bgr.shape[:2]
    sh, sw = enh.scaled_500ppi_gray.shape[:2]
    expected_scale = 500.0 / enh.estimated_ppi
    assert sh == pytest.approx(ch * expected_scale, abs=3.0)
    assert sw == pytest.approx(cw * expected_scale, abs=3.0)
    assert sh < ch and sw < cw  # Must DOWNSCALE a macro photo, never upscale it!

    # Also test a finer 6.0 px wavelength (333.3 PPI -> scale ~1.5x upscale)
    ridge_fine = np.tanh(3.5 * np.cos(2.0 * np.pi * yy / 6.0))
    img_fine = np.full((h, w, 3), (38, 42, 48), dtype=np.uint8)
    img_fine[finger, 0] = np.clip(122.0 + 36.0 * ridge_fine[finger], 0, 255).astype(np.uint8)
    img_fine[finger, 1] = np.clip(150.0 + 42.0 * ridge_fine[finger], 0, 255).astype(np.uint8)
    img_fine[finger, 2] = np.clip(192.0 + 40.0 * ridge_fine[finger], 0, 255).astype(np.uint8)

    res_fine = pipeline.run_extract(img_fine, consent_confirmed=True)
    assert res_fine.status == PipelineStatus.OK
    enh_fine = res_fine.enhancement
    assert enh_fine is not None and enh_fine.scaled_500ppi_gray is not None
    assert 300.0 <= enh_fine.estimated_ppi <= 370.0
    assert enh_fine.scaled_500ppi_gray.shape[0] > res_fine.capture.cropped_bgr.shape[0]
    assert enh_fine.scaled_500ppi_gray.shape[1] > res_fine.capture.cropped_bgr.shape[1]


def test_m2_polarity_inversion_restores_masked_pixels_to_white() -> None:
    """Fix #2: masked-out (glare / inactive / exterior) pixels stay white (255) after inversion."""
    from photo_fp.enhancement.service import EnhancementProcessorService
    from photo_fp.schemas import CaptureResult

    h, w = 360, 300
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    mask = ((((xx - w / 2.0) / 110.0) ** 2 + ((yy - h / 2.0) / 150.0) ** 2) <= 1.0).astype(np.uint8) * 255

    # Narrow bright ridges on broad dark valleys -> positive skew -> triggers polarity_inverted=True
    wave = np.cos(2.0 * np.pi * yy / 10.0)
    bright_ridges = np.where(wave > 0.45, 225.0, 75.0)
    bgr = np.full((h, w, 3), 20, dtype=np.uint8)
    fg = mask > 0
    bgr[fg, 0] = np.clip(bright_ridges[fg] * 0.72, 0, 255).astype(np.uint8)
    bgr[fg, 1] = np.clip(bright_ridges[fg] * 0.88, 0, 255).astype(np.uint8)
    bgr[fg, 2] = np.clip(bright_ridges[fg] * 1.0, 0, 255).astype(np.uint8)

    # Insert an interior specular glare spot (should be masked out to 255, NOT inverted to 0!)
    glare = (((xx - w / 2.0) ** 2 + (yy - h / 2.0) ** 2) <= (18.0**2)) & fg
    bgr[glare] = (255, 255, 255)

    cap = CaptureResult(
        blur_variance=300.0,
        glare_fraction=0.02,
        mean_brightness=120.0,
        underexposed_fraction=0.0,
        overexposed_fraction=0.02,
        quality_score=90.0,
        is_acceptable=True,
        mask=mask,
        cropped_bgr=bgr,
        estimated_ppi=500.0,
        ppi_source="ruler_manual",
        is_stub=False,
    )
    enh = EnhancementProcessorService().enhance(cap)
    assert enh.is_acceptable is True
    assert enh.polarity_inverted is True
    assert enh.gabor_enhanced is not None

    # Glare ROI (eroded slightly inside blob) must remain strictly 255 (white), never 0 (black blotch)
    glare_core = (((xx - w / 2.0) ** 2 + (yy - h / 2.0) ** 2) <= (10.0**2)) & fg
    assert int(enh.gabor_enhanced[glare_core].min()) == 255
    assert int(enh.gabor_enhanced[glare_core].max()) == 255
    # Exterior background must remain strictly 255
    assert int(enh.gabor_enhanced[~fg].min()) == 255
    assert int(enh.gabor_enhanced[~fg].max()) == 255


def test_m2_rejects_multi_finger_and_open_hand(tmp_path: Path) -> None:
    """Fix #3: reject multi-finger silhouettes and the real open-hand debug image."""
    pipeline = FingerprintPipeline(_make_m2_config(tmp_path))

    # Synthetic 3-finger hand silhouette (always runs even without data/samples/)
    h, w = 640, 560
    img = np.full((h, w, 3), (38, 42, 48), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, (280, 440), (140, 130), 0, 0, 360, 255, -1)  # palm
    cv2.rectangle(mask, (150, 130), (205, 420), 255, -1)  # finger 1
    cv2.rectangle(mask, (250, 90), (308, 420), 255, -1)   # finger 2
    cv2.rectangle(mask, (355, 140), (410, 420), 255, -1)  # finger 3
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ridge = np.cos(2.0 * np.pi * yy / 9.0)
    fg = mask > 0
    img[fg, 0] = np.clip(122.0 + 34.0 * ridge[fg], 0, 255).astype(np.uint8)
    img[fg, 1] = np.clip(150.0 + 40.0 * ridge[fg], 0, 255).astype(np.uint8)
    img[fg, 2] = np.clip(192.0 + 38.0 * ridge[fg], 0, 255).astype(np.uint8)

    res_syn = pipeline.run_extract(img, consent_confirmed=True)
    assert res_syn.status == PipelineStatus.REJECTED
    assert QualityRejectionReason.MULTIPLE_FINGERS_OR_HAND in res_syn.rejection_reasons
    assert res_syn.enhancement is None
    assert res_syn.template is None

    # Real open-hand debug image in data/debug/ (if present)
    open_hand_path = Path("data/debug/Open hand against charcoal background.png")
    if open_hand_path.is_file():
        open_hand_bgr = cv2.imread(str(open_hand_path), cv2.IMREAD_COLOR)
        res_hand = pipeline.run_extract(open_hand_bgr, consent_confirmed=True)
        assert res_hand.status == PipelineStatus.REJECTED
        assert QualityRejectionReason.MULTIPLE_FINGERS_OR_HAND in res_hand.rejection_reasons
        assert res_hand.enhancement is None
        assert res_hand.template is None

