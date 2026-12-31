"""M1 end-to-end smoke tests (Agent 6 owns).

Covers:
- Schema validation & quality rejection reason codes
- End-to-end stub pipeline (Stages 2 -> 3 -> 4) array dtype/shape contracts
- Quality rejection short-circuiting (no ridges invented, no template returned)
- AES-256-GCM encrypted storage round-trip, ciphertext leakage check,
  wrong-key failure, AAD tampering detection, consent enforcement, 0600 perms, deletion
- FastAPI TestClient smoke tests (/health, /, /extract w/ and w/o consent,
  /templates, /compare, DELETE /templates/{id})
- CLI end-to-end smoke test (extract, list, compare, delete) using a temp dir
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from photo_fp.api.app import create_app
from photo_fp.cli import main as cli_main, make_synthetic_test_pattern
from photo_fp.config import AppConfig, StorageConfig
from photo_fp.pipeline import FingerprintPipeline
from photo_fp.schemas import (
    FingerprintTemplate,
    MatchDecision,
    Minutia,
    MinutiaType,
    PipelineStatus,
    QualityRejectionReason,
)
from photo_fp.storage import (
    ConsentRequiredError,
    DecryptionError,
    EncryptedTemplateStore,
    generate_key_bytes,
)


def _make_config(tmp_path: Path) -> AppConfig:
    return AppConfig(
        storage=StorageConfig(
            template_dir=tmp_path / "templates",
            key_file_path=tmp_path / "keys" / "test.key",
        ),
        stub_mode=True,
    )


def _encode_png_bytes(image_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", image_bgr)
    assert ok
    return buf.tobytes()


def test_schema_validation_and_liveness_flag() -> None:
    tpl = FingerprintTemplate(
        template_id="valid_tpl-01",
        source_finger_label="test_finger",
        width=480,
        height=640,
        ppi=500,
        quality_score=82.5,
        minutiae=[
            Minutia(x=10.0, y=20.0, angle_rad=1.2, minutia_type=MinutiaType.ENDING, quality=0.7)
        ],
        extraction_backend="m1_stub_no_real_minutiae",
        consent_confirmed=True,
        is_stub=True,
    )
    assert tpl.liveness_verified is False

    # Reject path-traversal characters in template_id
    with pytest.raises(ValueError):
        FingerprintTemplate(
            template_id="../escape",
            width=100,
            height=100,
            quality_score=50.0,
            extraction_backend="test",
            consent_confirmed=True,
        )


def test_pipeline_stub_end_to_end_contracts(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    pipeline = FingerprintPipeline(cfg)
    img = make_synthetic_test_pattern(width=480, height=640)

    res = pipeline.run_extract(
        img,
        consent_confirmed=True,
        source_finger_label="synthetic_label",
        template_id="tpl_smoke_1",
    )

    assert res.status == PipelineStatus.STUB
    assert res.is_stub is True
    assert res.liveness_detection_implemented is False
    assert res.rejection_reasons == []
    assert res.capture is not None
    assert res.capture.mask is not None and res.capture.mask.dtype == np.uint8
    assert res.capture.cropped_bgr is not None and res.capture.cropped_bgr.shape == img.shape

    assert res.enhancement is not None
    assert res.enhancement.clahe_gray is not None and res.enhancement.clahe_gray.dtype == np.uint8
    assert res.enhancement.normalized_gray is not None and res.enhancement.normalized_gray.dtype == np.float32
    assert res.enhancement.orientation_field is not None and res.enhancement.orientation_field.dtype == np.float32
    assert res.enhancement.frequency_field is not None and res.enhancement.frequency_field.dtype == np.float32
    assert res.enhancement.gabor_enhanced is not None and res.enhancement.gabor_enhanced.dtype == np.uint8
    assert res.enhancement.scaled_500ppi_gray is not None and res.enhancement.scaled_500ppi_gray.dtype == np.uint8

    assert res.template is not None
    assert res.template.template_id == "tpl_smoke_1"
    assert res.template.is_stub is True
    assert res.template.liveness_verified is False
    assert len(res.template.minutiae) >= cfg.quality.min_minutiae_count

    stage_names = [s.name for s in res.stages]
    assert "stage_2_capture_qc" in stage_names
    assert "stage_2_finger_mask" in stage_names
    assert "stage_3_clahe" in stage_names
    assert "stage_3_gabor_enhanced" in stage_names
    assert "stage_3_scaled_500ppi" in stage_names
    assert "stage_4_minutiae_extraction" in stage_names

    match = pipeline.compare_templates(res.template, res.template)
    assert match.is_stub is True
    assert match.decision == MatchDecision.NOT_IMPLEMENTED
    assert match.normalized_score == pytest.approx(0.0)
    assert match.score == pytest.approx(0.0)
    assert match.matched_pairs == 0


def test_pipeline_rejects_missing_consent_and_invalid_image(tmp_path: Path) -> None:
    pipeline = FingerprintPipeline(_make_config(tmp_path))
    img = make_synthetic_test_pattern()

    res_no_consent = pipeline.run_extract(img, consent_confirmed=False)
    assert res_no_consent.status == PipelineStatus.REJECTED
    assert QualityRejectionReason.CONSENT_MISSING in res_no_consent.rejection_reasons
    assert res_no_consent.template is None

    res_invalid = pipeline.run_extract(None, consent_confirmed=True)
    assert res_invalid.status == PipelineStatus.REJECTED
    assert QualityRejectionReason.INVALID_IMAGE in res_invalid.rejection_reasons
    assert res_invalid.template is None


def test_pipeline_quality_rejection_short_circuits(tmp_path: Path) -> None:
    pipeline = FingerprintPipeline(_make_config(tmp_path))

    # Very dark, flat (blurry), tiny image -> must reject and NOT run enhancement/features
    bad_img = np.zeros((100, 100, 3), dtype=np.uint8)
    res = pipeline.run_extract(bad_img, consent_confirmed=True)

    assert res.status == PipelineStatus.REJECTED
    assert res.template is None
    assert res.enhancement is None
    assert QualityRejectionReason.LOW_RESOLUTION in res.rejection_reasons
    assert QualityRejectionReason.BLUR_EXCESSIVE in res.rejection_reasons
    assert QualityRejectionReason.EXPOSURE_TOO_DARK in res.rejection_reasons

    stage_names = [s.name for s in res.stages]
    assert "stage_3_gabor_enhanced" not in stage_names
    assert "stage_4_minutiae_extraction" not in stage_names


def test_encrypted_storage_security_and_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PHOTO_FP_KEY_B64", raising=False)
    cfg = _make_config(tmp_path)
    store = EncryptedTemplateStore(cfg.storage)

    # Key file created with 0600 permissions
    key_mode = stat.S_IMODE(os.stat(cfg.storage.key_file_path).st_mode)
    assert key_mode == 0o600

    secret_label = "VERY_SENSITIVE_FINGER_LABEL_DO_NOT_LEAK"
    tpl = FingerprintTemplate(
        template_id="enc_roundtrip_1",
        source_finger_label=secret_label,
        width=480,
        height=640,
        ppi=500,
        quality_score=88.0,
        minutiae=[
            Minutia(x=123.45, y=234.56, angle_rad=2.5, minutia_type=MinutiaType.BIFURCATION, quality=0.9)
        ],
        extraction_backend="m1_stub_no_real_minutiae",
        consent_confirmed=True,
        is_stub=True,
    )

    summary = store.save_template(tpl)
    assert summary.algorithm == "AES-256-GCM"

    enc_path = cfg.storage.template_dir / "enc_roundtrip_1.enc.json"
    assert enc_path.is_file()
    enc_mode = stat.S_IMODE(os.stat(enc_path).st_mode)
    assert enc_mode == 0o600

    raw_on_disk = enc_path.read_text(encoding="utf-8")
    assert secret_label not in raw_on_disk
    assert "123.45" not in raw_on_disk
    assert "234.56" not in raw_on_disk
    assert "minutiae" not in raw_on_disk

    loaded = store.load_template("enc_roundtrip_1")
    assert loaded == tpl

    # Wrong key must fail decryption
    wrong_store = EncryptedTemplateStore(cfg.storage, key=generate_key_bytes())
    with pytest.raises(DecryptionError):
        wrong_store.load_template("enc_roundtrip_1")

    # Tampered outer metadata must fail AAD check
    envelope = json.loads(raw_on_disk)
    envelope["created_at_utc"] = "1999-01-01T00:00:00+00:00"
    enc_path.write_text(json.dumps(envelope), encoding="utf-8")
    with pytest.raises(DecryptionError):
        store.load_template("enc_roundtrip_1")

    # Consent enforcement
    no_consent = tpl.model_copy(update={"template_id": "no_consent_1", "consent_confirmed": False})
    with pytest.raises(ConsentRequiredError):
        store.save_template(no_consent)

    # Deletion
    assert store.delete_template("enc_roundtrip_1") is True
    assert store.delete_template("enc_roundtrip_1") is False
    assert not enc_path.exists()


def test_fastapi_endpoints_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PHOTO_FP_KEY_B64", raising=False)
    app = create_app(_make_config(tmp_path))
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["local_only"] is True
    assert body["liveness_detection_implemented"] is False
    assert body["encryption_algorithm"] == "AES-256-GCM"

    r_ui = client.get("/")
    assert r_ui.status_code == 200
    assert "No Liveness Detection" in r_ui.text
    assert "not_implemented" in r_ui.text

    png_bytes = _encode_png_bytes(make_synthetic_test_pattern())

    # Without consent -> 400 CONSENT_MISSING
    r_no_consent = client.post(
        "/api/v1/extract",
        files={"file": ("test.png", png_bytes, "image/png")},
        data={"consent": "false", "save": "true"},
    )
    assert r_no_consent.status_code == 400
    assert "CONSENT_MISSING" in r_no_consent.json()["detail"]["rejection_reasons"]

    # With consent -> 200 stub result + saved encrypted template
    r_extract_a = client.post(
        "/api/v1/extract",
        files={"file": ("a.png", png_bytes, "image/png")},
        data={"consent": "true", "save": "true", "label": "api_label_a", "template_id": "api_tpl_a"},
    )
    assert r_extract_a.status_code == 200
    ext_a = r_extract_a.json()
    assert ext_a["status"] == "stub"
    assert ext_a["is_stub"] is True
    assert ext_a["liveness_detection_implemented"] is False
    assert ext_a["template_id"] == "api_tpl_a"
    assert ext_a["saved"]["algorithm"] == "AES-256-GCM"
    assert any(s["preview_data_url"] and s["preview_data_url"].startswith("data:image/png;base64,") for s in ext_a["stages"])

    # List templates (ensure no biometric label leakage)
    r_list = client.get("/api/v1/templates")
    assert r_list.status_code == 200
    list_text = r_list.text
    assert "api_tpl_a" in list_text
    assert "api_label_a" not in list_text
    assert "minutiae" not in list_text

    # Compare
    r_cmp = client.post(
        "/api/v1/compare",
        json={"template_a_id": "api_tpl_a", "template_b_id": "api_tpl_a"},
    )
    assert r_cmp.status_code == 200
    cmp_body = r_cmp.json()
    assert cmp_body["is_stub"] is True
    assert cmp_body["decision"] == "not_implemented"
    assert cmp_body["score"] == 0.0

    # Delete
    r_del = client.delete("/api/v1/templates/api_tpl_a")
    assert r_del.status_code == 200
    assert r_del.json()["deleted"] is True

    r_del_again = client.delete("/api/v1/templates/api_tpl_a")
    assert r_del_again.status_code == 404


def test_cli_end_to_end_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PHOTO_FP_KEY_B64", raising=False)
    tpl_dir = tmp_path / "cli_tpl"
    key_file = tmp_path / "cli_key" / "k.key"

    # Extract with synthetic test pattern
    rc = cli_main(
        [
            "--template-dir", str(tpl_dir),
            "--key-file", str(key_file),
            "--stub",
            "extract",
            "--synthetic-test-pattern",
            "--consent",
            "--label", "cli_secret_label",
            "--template-id", "cli_tpl_1",
            "--save",
        ]
    )
    assert rc == 0
    out_extract = json.loads(capsys.readouterr().out)
    assert out_extract["status"] == "stub"
    assert out_extract["template_id"] == "cli_tpl_1"
    assert out_extract["saved"]["algorithm"] == "AES-256-GCM"
    assert "cli_secret_label" not in json.dumps(out_extract)

    # List
    rc = cli_main(["--template-dir", str(tpl_dir), "--key-file", str(key_file), "list"])
    assert rc == 0
    out_list = json.loads(capsys.readouterr().out)
    assert out_list["count"] == 1

    # Compare
    rc = cli_main(
        ["--template-dir", str(tpl_dir), "--key-file", str(key_file), "compare", "cli_tpl_1", "cli_tpl_1"]
    )
    assert rc == 0
    out_cmp = json.loads(capsys.readouterr().out)
    assert out_cmp["decision"] == "not_implemented"
    assert out_cmp["is_stub"] is True

    # Delete
    rc = cli_main(["--template-dir", str(tpl_dir), "--key-file", str(key_file), "delete", "cli_tpl_1"])
    assert rc == 0
    out_del = json.loads(capsys.readouterr().out)
    assert out_del["deleted"] is True
