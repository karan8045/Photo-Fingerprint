# Photo-Fingerprint Architecture (Single Source of Truth)

**Milestone:** M1 (Runnable Architecture Skeleton & Stub Pipeline)
**Author:** Agent 1 (Architect)
**Runtime:** Python 3.11 (`.venv`), 100% local execution, no external biometric API calls.

> **IMPORTANT NOTICES**
> 1. **No Liveness Detection:** Anti-spoofing / presentation attack detection is **NOT implemented yet**. Every template carries `liveness_verified: false` and every pipeline/API response reports `liveness_detection_implemented: false`.
> 2. **M1 Stub Honesty:** Stages 2–4 currently emit clearly labeled placeholder outputs (`is_stub: true`, `extraction_backend: "m1_stub_no_real_minutiae"`, `matcher_backend: "m1_stub_matcher"`). No ridges or real minutiae are fabricated.
> 3. **Consent Only:** Only consented photos of the user's own fingers or properly licensed datasets may be processed. Both the pipeline and encrypted storage enforce `consent_confirmed=True`.

---

## 1. Folder Layout & File-Ownership Matrix (Agents 1–7)

To allow parallel development without merge conflicts, each agent owns a strict directory or file boundary:

| Agent | Role | Owned Paths | Must NOT Edit |
| :--- | :--- | :--- | :--- |
| **Agent 1** | Architect | `pyproject.toml`, `.gitignore`, `README.md`, `docs/ARCHITECTURE.md`, `docs/LICENSES.md`, `src/photo_fp/__init__.py`, `src/photo_fp/config.py`, `src/photo_fp/schemas.py`, `src/photo_fp/storage.py`, `src/photo_fp/pipeline.py`, `src/photo_fp/cli.py` | Stage internals owned by Agents 2–5, `tests/`, `docs/SECURITY.md` |
| **Agent 2** | Capture & Segmentation | `src/photo_fp/capture/` (`__init__.py`, `service.py`, future helpers) | `schemas.py`, `storage.py`, `pipeline.py`, other stage packages |
| **Agent 3** | Ridge Enhancement | `src/photo_fp/enhancement/` (`__init__.py`, `service.py`, future helpers) | `schemas.py`, `storage.py`, `pipeline.py`, other stage packages |
| **Agent 4** | Features & Matching | `src/photo_fp/features/` (`__init__.py`, `service.py`, future `matcher_eval.py`) | `schemas.py`, `storage.py`, `pipeline.py`, other stage packages |
| **Agent 5** | API & Local UI | `src/photo_fp/api/` (`__init__.py`, `app.py`, `templates/index.html`) | `schemas.py`, `storage.py`, `pipeline.py`, other stage packages |
| **Agent 6** | Testing & Evaluation | `tests/` (`test_m1_smoke.py`, future unit/e2e/eval suites), `src/photo_fp/evaluation/` | Core contracts unless proposing schema changes via Agent 1 |
| **Agent 7** | Security & Privacy | `docs/SECURITY.md` (and security reviews/audits across modules) | Feature code unless coordinating through owner |

---

## 2. End-to-End Data Flow

```mermaid
flowchart LR
    U["Local Image File or Upload\n(+ explicit consent=true)"] --> V["Input & Consent Gate\n(pipeline.py)"]
    V --> S2["Stage 2: CaptureProcessor\n(capture/service.py)\nQC + Mask + Alignment"]
    S2 -->|"is_acceptable = False"| REJ["REJECTED\n(QualityRejectionReason[])\nShort-circuit: no ridges invented"]
    S2 -->|"is_acceptable = True"| S3["Stage 3: EnhancementProcessor\n(enhancement/service.py)\nCLAHE + Norm + Orient/Freq + Gabor + 500 PPI"]
    S3 -->|"is_acceptable = False"| REJ
    S3 -->|"is_acceptable = True"| S4["Stage 4: FeatureExtractor\n(features/service.py)\nMinutiae Extraction"]
    S4 -->|"insufficient / rejected"| REJ
    S4 -->|"FingerprintTemplate"| ENC["EncryptedTemplateStore\n(storage.py)\nAES-256-GCM + AAD + 0600 perms"]
    ENC --> DISK["data/templates/<id>.enc.json\n(untracked, ciphertext only)"]
    DISK --> CMP["TemplateMatcher\n(features/service.py)\nIn-memory decrypt & compare"]
```

---

## 3. Standardized NumPy Array Conventions

Defined and validated in `src/photo_fp/schemas.py`:

| Stage / Field | Dtype | Shape | Range / Semantics |
| :--- | :--- | :--- | :--- |
| Input `image_bgr` | `uint8` | `(H, W, 3)` | OpenCV BGR channel order |
| `CaptureResult.mask` | `uint8` | `(H, W)` | Binary mask `{0, 255}` |
| `CaptureResult.cropped_bgr` | `uint8` | `(H, W, 3)` | Cropped & aligned BGR finger ROI |
| `EnhancementResult.clahe_gray` | `uint8` | `(H, W)` | Contrast-limited adaptive histogram equalized image |
| `EnhancementResult.normalized_gray` | `float32` | `(H, W)` | Normalized grayscale `[0.0, 1.0]` |
| `EnhancementResult.orientation_field` | `float32` | `(H, W)` | Local ridge orientation in radians `[0.0, pi)` |
| `EnhancementResult.frequency_field` | `float32` | `(H, W)` | Local ridge spatial frequency (cycles/pixel, `>= 0.0`) |
| `EnhancementResult.gabor_enhanced` | `uint8` | `(H, W)` | Enhanced ridge image |
| `EnhancementResult.scaled_500ppi_gray` | `uint8` | `(H_500, W_500)` | Rescaled to 500 PPI target, optional horizontal mirror |

---

## 4. Explicit Quality Rejection Codes (`QualityRejectionReason`)

If image or ridge quality falls below thresholds in `src/photo_fp/config.py`, the pipeline **must** reject with one or more codes rather than hallucinating ridges:

- `BLUR_EXCESSIVE` — Laplacian variance below `min_blur_variance`
- `GLARE_EXCESSIVE` — Specular highlight fraction above `max_glare_fraction`
- `EXPOSURE_TOO_DARK` — Mean brightness below `min_mean_brightness` or underexposed fraction above threshold
- `EXPOSURE_TOO_BRIGHT` — Mean brightness above `max_mean_brightness` or overexposed fraction above threshold
- `FINGER_NOT_FOUND` — No valid finger ROI segmented (Stage 2, real detector in M2)
- `LOW_RESOLUTION` — Image dimensions below `min_image_width`/`min_image_height`
- `LOW_RIDGE_CLARITY` — Quality score below minimum capture/enhancement threshold
- `INVALID_IMAGE` — Corrupted, unreadable, empty, or wrong tensor shape/dtype
- `CONSENT_MISSING` — Explicit user consent flag was not confirmed
- `INSUFFICIENT_MINUTIAE` — Fewer than `min_minutiae_count` valid minutiae extracted

---

## 5. Canonical Template Schema (`FingerprintTemplate`)

Serialized strictly inside AES-256-GCM ciphertext (never plaintext on disk):

- `template_id` (`str`, ASCII `[a-zA-Z0-9_-]`)
- `schema_version` (`"1.0.0"`)
- `created_at_utc` (ISO-8601 UTC timestamp)
- `source_finger_label` (optional non-PII label, **encrypted only**)
- `width`, `height` (`int > 0`), `ppi` (`int`, default `500`), `mirrored` (`bool`)
- `quality_score` (`float`, `0–100`)
- `minutiae` (`list[Minutia]`: `x`, `y`, `angle_rad` in `[0, 2*pi)`, `minutia_type` in `{"ending", "bifurcation"}`, `quality` in `[0, 1]`)
- `extraction_backend` (`str`)
- `consent_confirmed` (`bool`, must be `True` to save)
- `is_stub` (`bool`)
- `liveness_verified` (`Literal[False]`)

---

## 6. Encrypted Storage Envelope (`*.enc.json`)

Implemented in `src/photo_fp/storage.py`:

- **Cipher:** `AES-256-GCM` via `cryptography.hazmat.primitives.ciphers.aead.AESGCM`
- **Key Management:**
  1. Preferred: `PHOTO_FP_KEY_B64` environment variable (base64-encoded 32 bytes).
  2. Fallback: local untracked file `data/keys/photo_fp.key` created with `0600` permissions (`0700` dir).
- **Nonce:** Fresh random 96-bit (12-byte) nonce per write via `secrets.token_bytes(12)`.
- **AAD:** Canonical JSON of `(envelope_version, algorithm, template_id, created_at_utc, consent_confirmed, key_id)` passed as GCM Associated Authenticated Data to detect metadata tampering.
- **Outer JSON fields (non-biometric only):**
  - `envelope_version`, `algorithm`, `template_id`, `created_at_utc`, `consent_confirmed`, `key_id`, `nonce_b64`, `aad_b64`, `ciphertext_b64`.
- **Atomicity & Permissions:** Written via temp sibling file + `fsync` + `chmod 0600` + `os.replace`.
- **Leakage guarantee:** `minutiae`, `width`, `height`, `quality_score`, and `source_finger_label` never appear outside `ciphertext_b64`.

---

## 7. CLI & Local API Contracts

### CLI (`photo-fp`)
- `photo-fp extract (--image PATH | --synthetic-test-pattern) --consent [--label LABEL] [--template-id ID] [--save]`
- `photo-fp compare TEMPLATE_A TEMPLATE_B`
- `photo-fp list`
- `photo-fp delete TEMPLATE_ID`

### Local FastAPI (`127.0.0.1:8000`)
- `GET /health` — runtime status, `local_only: true`, `is_stub`, `liveness_detection_implemented: false`, `encryption_algorithm`
- `GET /` — minimal local HTML upload UI with mandatory consent checkbox & stage preview cards
- `POST /api/v1/extract` — multipart form (`file`, `consent`, optional `label`, `save`, `template_id`)
- `GET /api/v1/templates` — non-biometric metadata summaries only
- `POST /api/v1/compare` — JSON `{ "template_a_id": "...", "template_b_id": "..." }`
- `DELETE /api/v1/templates/{template_id}` — deletes encrypted envelope file

---

## 8. Extension Interfaces (`typing.Protocol`)

Agents 2, 3, and 4 implement these protocols defined in `src/photo_fp/schemas.py`:
- `CaptureProcessor.process(image_bgr: np.ndarray) -> CaptureResult`
- `EnhancementProcessor.enhance(capture: CaptureResult) -> EnhancementResult`
- `FeatureExtractor.extract(enhancement, *, consent_confirmed, source_finger_label=None, template_id=None) -> tuple[FingerprintTemplate | None, list[QualityRejectionReason]]`
- `TemplateMatcher.compare(template_a, template_b) -> MatchResult`
- `TemplateStore` (`save_template`, `load_template`, `list_templates`, `delete_template`)
