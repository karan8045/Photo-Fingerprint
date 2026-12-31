# Security & Privacy Audit Report (Agent 7)

> **Owner:** Agent 7 (Security & Privacy Reviewer)
> **Audit Date:** 2026-12-31
> **Audit Scope:** Full repository at `/Users/karan/Github/Photo-Fingerprint` (excluding `.venv/` and binary file contents under `data/`)
> **Git State:** Pre-`git init` (not yet a git repository; zero commit history)
> **Test Baseline:** `pytest -q --tb=no` → `15 passed, 1 warning`
> **Code Changes by Agent 7:** None (`src/` and `scripts/` untouched; recommended fixes listed below for owner review)

---

## Executive Summary

| Severity | Count | Summary |
| :--- | :---: | :--- |
| **Critical** | **0** | No hardcoded secrets, private keys, API tokens, or biometric data found outside `data/`. |
| **High** | **0** | No unencrypted template storage, traversal bypasses, XSS sinks, or missing consent gates on core extraction/storage paths. |
| **Medium** | **3** | Decompression-bomb / huge-dimension decode risk (`MED-01`); missing Host/Origin/CSRF protections on local FastAPI servers (`MED-02`); unguarded non-loopback bind host (`MED-03`). |
| **Low** | **12** | Envelope ID mismatch check, key-file mode check, `template_id` length/500 handling, error detail leakage, `mark_ruler_points.py` extension & finite checks, `.gitignore` hardening, `data/` file modes, filename/path logging, HTTP security headers, and dependency/packaging hygiene. |
| **Info** | **8** | APFS/SSD `unlink()` caveats, key co-location, multipart temp spooling, silent overwrite & dir `fsync`, Python memory zeroing limits, offline script consent UX, lockfile/DS_Store notes, and future M3 matcher binary checklist. |

**Push Readiness Verdict:** **Safe to initialize git and push source code** once you verify `.gitignore` / staged file list via the pre-push checklist below. The 3 Medium findings affect local runtime hardening rather than repository leaks and should be remediated before exposing the UI/API beyond trusted single-user testing.

---

## Critical Limitation: NO Liveness Detection Yet

**Presentation attack detection (anti-spoofing / liveness detection) is NOT implemented.**
A printed photo, screen replay, or spoofed artifact could pass M2 quality gates if sharpness, brightness, and segmentation succeed. **Do not deploy this prototype for authentication, access control, or identity verification.**

Verified explicitly across code, API, UI, CLI, and docs:
- `src/photo_fp/__init__.py:17` — `LIVENESS_DETECTION_IMPLEMENTED = False`
- `src/photo_fp/config.py:96,149` — `liveness_detection_enabled: bool = False`
- `src/photo_fp/schemas.py:238,315` — `FingerprintTemplate.liveness_verified: Literal[False] = False` and `PipelineResult.liveness_detection_implemented: bool = False`
- `src/photo_fp/pipeline.py:124,150,207,294,323,363` — always returns `liveness_detection_implemented=False`
- `src/photo_fp/features/service.py:94` — stub template sets `liveness_verified=False`
- `src/photo_fp/api/app.py:244,322,353` — `/health`, `POST /api/v1/extract`, and `GET /api/v1/templates` report `liveness_detection_implemented: false`
- `src/photo_fp/api/templates/index.html:281,804` — prominent warning banner and result badge
- `src/photo_fp/cli.py:160,278,392` — composite banner, `extract` JSON, and `batch-m2` summary report explicitly disclose `NOT implemented` / `false`
- `README.md:9` and `docs/ARCHITECTURE.md:8` — explicit no-liveness warnings

---

## Audit Coverage Summary (Areas 1–8)

### 1. Credentials & Secrets — PASS
- Full regex scan across all text files (excluding `.venv/`, `data/`, `__pycache__/`, `.pytest_cache/`) returned **0 matches** for AWS keys (`AKIA`/`ASIA`), GitHub tokens (`ghp_`/`github_pat_`), API keys (`sk-`/`AIza`), Slack tokens, PEM private keys, hardcoded passwords/secrets/tokens, or hardcoded `PHOTO_FP_KEY_B64` values.
- No `.env`, `.env.*`, `*.key`, `*.pem`, `*.p12`, or `*.pfx` files exist in the repository (`data/keys/` does not exist yet).
- No external network URLs or third-party API calls exist in source code or HTML templates.

### 2. Biometric / PII Commit Safety — PASS (with Low hardening note)
- Verified via recursive file scan that **zero** biometric images, templates, keys, or `ruler_points.json` files exist outside `data/`.
- All sample images (20 `.jpg`), composite outputs (`.png`), `summary.json`, `auto_checks.json`, and `ruler_points.json` reside strictly inside `data/`.
- Verified `.gitignore` covers:
  - Virtualenv & cache: `.venv/` (`L8`), `venv/`, `env/`, `__pycache__/`, `.pytest_cache/`
  - Secrets & keys: `.env` (`L26`), `.env.*` (`L27`), `*.key` (`L28`), `*.pem` (`L29`), `*.p12`, `*.pfx`, `*.jks`, `*.keystore` (`L33`), `secrets/`, `keys/`, `photo_fp.key`, `*.enc` (`L37`), `*.enc.json` (`L38`)
  - Biometric data & images: `data/` (`L41`), `*.jpg` (`L48`), `*.jpeg`, `*.jpe`, `*.png` (`L51`), `*.bmp`, `*.dib`, `*.tif`, `*.tiff`, `*.wsq`, `*.webp`, `*.heic`, `*.heif`, `*.raw`
  - Templates: `*.min` (`L61`), `*.xyt` (`L62`), `*.tpl` (`L63`), `*.iso19794`, `*.fmr`, `*.ansi378`
  - Logs, reports & OS files: `logs/` (`L69`), `*.log`, `reports/` (`L71`), `artifacts/`, `debug_outputs/`, `.DS_Store` (`L76`)
- Minor gaps tracked in `LOW-08` (`ruler_points.json` / `*.dng` / case sensitivity) and `LOW-09` (`data/` permissions).

### 3. Encryption & Storage (`src/photo_fp/storage.py`) — PASS (with Low/Info notes)
- **Cipher:** `AES-256-GCM` via `cryptography.hazmat.primitives.ciphers.aead.AESGCM` with strict 32-byte key validation (`storage.py:141,154,175`).
- **Nonce:** Fresh random 96-bit (12-byte) nonce per write via `secrets.token_bytes(12)` (`storage.py:206`). Safe up to ~2³² encryptions per key.
- **AAD Binding:** Canonical sorted JSON of `(envelope_version, algorithm, template_id, created_at_utc, consent_confirmed, key_id)` (`storage.py:78-94`) verified on decrypt (`storage.py:272-279`).
- **Plaintext Separation:** Biometric payload (`minutiae`, `width`, `height`, `quality_score`, `source_finger_label`) exists only inside `ciphertext_b64`.
- **Atomic Writes & Permissions:** `_atomic_write_bytes()` (`storage.py:98-123`) writes via sibling `tempfile.mkstemp`, `flush()`, `os.fsync()`, `os.chmod(tmp_path, 0o600)`, `os.replace()`, and `os.chmod(parent, 0o700)`.
- **Safe Deletion Caveat:** `delete_template()` calls `path.unlink()` (`storage.py:315`). On SSDs and APFS (copy-on-write, snapshots, wear-leveling), `unlink()` does not overwrite physical flash blocks — see `INFO-01` (cryptographic erasure by key destruction).
- Minor improvements tracked in `LOW-01`, `LOW-02`, `LOW-03`, `INFO-01`, `INFO-02`, `INFO-04`, `INFO-05`.

### 4. Logging & Information Disclosure — PASS (with Low notes)
- No `logging` module calls, log files, or Python traceback dumps are emitted by `cli.py`, `api/app.py`, `storage.py`, `mark_ruler_points.py`, or `verify_ruler_auto.py`.
- No raw image bytes, decoded pixels, minutiae coordinates, `source_finger_label`, or encryption keys are logged or printed by CLI/API/storage.
- Note: `POST /api/v1/extract` intentionally returns derived stage preview PNGs (`preview_data_url`) directly to the requesting local client; do not log HTTP response bodies or place behind a logging reverse proxy.
- Minor leaks tracked in `LOW-05` (internal `StorageError` `key_path` & uncaught `get_store()`) and `LOW-10` (biometric filenames/paths in CLI/script stdout and JSON summaries).

### 5. Consent Enforcement — PASS
- **Pipeline (`src/photo_fp/pipeline.py:108-125`):** Rejects with `CONSENT_MISSING` before any image validation or stage execution.
- **Extractor (`src/photo_fp/features/service.py:48-49`):** Re-checks `consent_confirmed` defensively.
- **Storage (`src/photo_fp/storage.py:199-202`):** Raises `ConsentRequiredError` if `require_consent and not template.consent_confirmed`; `EncryptedTemplateEnvelope.consent_confirmed` is strictly `Literal[True]` (`src/photo_fp/schemas.py:278`).
- **CLI (`src/photo_fp/cli.py:261,311-313`):** Both `extract` and `batch-m2` reject without `--consent` (exit code 2).
- **API & UI (`src/photo_fp/api/app.py:268`, `src/photo_fp/api/templates/index.html:344,740`):** `consent` defaults to `Form(False)` and returns HTTP 400 `CONSENT_MISSING`; UI checkbox is `required` with JS check.
- Note on offline helper scripts tracked in `INFO-06`.

### 6. API & Local Tool Security — NEEDS HARDENING (Medium/Low items)
- **Local-only binding:** Defaults to `127.0.0.1` (`config.py:81,135`, `mark_ruler_points.py:560`), but non-loopback hosts are not guarded (`MED-03`).
- **Path traversal:** `storage._validate_template_id()` (`storage.py:70-75`) enforces ASCII `[a-zA-Z0-9_-]`. `mark_ruler_points.py:521-545` verifies `Path(filename).name == filename` and `target.resolve().parent == samples_dir.resolve()`, blocking traversal and symlink escapes. Missing extension filter tracked in `LOW-06`.
- **Upload size limit:** `app.py:286-293` caps reads at `max_upload_bytes + 1` (15 MiB + 1) and returns HTTP 413. Missing pixel-dimension / decompression-bomb check tracked in `MED-01`.
- **XSS & external requests:**
  - `src/photo_fp/api/templates/index.html`: **zero** external URLs/CDNs; all dynamic text uses `.textContent`; all `.innerHTML` occurrences (`L648-650,729-730,765,785-786`) only clear children (`= ''`); `encodeURIComponent()` used on DELETE (`L677`); `preview_data_url` is server-generated `data:image/png;base64,...`.
  - `scripts/mark_ruler_points.py` (`HTML_PAGE`): **zero** external URLs/CDNs; **zero** `innerHTML` uses (uses `replaceChildren()` and `textContent`); `encodeURIComponent()` used on image URLs.
- **CORS / CSRF / Host / Headers:** No `CORSMiddleware` is enabled (good — browser same-origin policy applies). However, `TrustedHostMiddleware`, `Origin` checks, and CSRF tokens are absent (`MED-02`), as are security response headers (`LOW-11`).
  - *Specific risk note:* `POST /api/v1/extract` accepts `multipart/form-data`, which is a CORS **simple request** — a malicious web page visited locally could trigger a blind cross-origin POST to `http://127.0.0.1:8000/api/v1/extract`. `POST /api/v1/compare` and `POST /api/save` require `application/json` (preflight-blocked without CORS), and `DELETE` triggers preflight, **except** under DNS rebinding where a malicious domain resolving to `127.0.0.1` bypasses same-origin protections entirely on both apps (including reading local sample photos via `mark_ruler_points.py`'s `/api/image/{filename}`).

### 7. Liveness Detection Disclosure — PASS
- Documented clearly in `README.md`, `docs/ARCHITECTURE.md`, `docs/SECURITY.md`, UI banner, CLI composites, and API/pipeline schemas (`LIVENESS_DETECTION_IMPLEMENTED = False`).

### 8. Dependency & Packaging Hygiene — Low/Info items
- Installed versions verified: `fastapi 0.170.9`, `starlette 1.11.2`, `httpx 0.29.0`, `cryptography 51.0.1`, `setuptools 84.0.0`.
- Tracked in `LOW-12` (`httpx` deprecation warning, legacy non-SPDX license table, version/status drift) and `INFO-07` / `INFO-08`.

---

## Detailed Findings & Recommended Fixes (Not Yet Applied)

### Medium Findings

#### `MED-01` — No Decompression-Bomb / Oversized Image Dimension Check Before Decode
- **Locations:** `src/photo_fp/api/app.py:58-63` (`_decode_upload_bgr`), `src/photo_fp/cli.py:50-55` (`_load_image_bgr`), `src/photo_fp/cli.py:338` (`batch-m2`).
- **Risk:** A crafted small PNG/TIFF under the 15 MiB upload limit can declare huge pixel dimensions (e.g., 20,000 × 20,000 px), causing `cv2.imdecode` / `cv2.imread` to allocate gigabytes of RAM (local DoS / OOM). Note that `enhancement/service.py:119-121,463-485` already caps *output* dimensions (`max_scaled_side_px=4096`), which is great defense-in-depth, but occurs *after* decoding.
- **Recommended Fix:**
  1. Set `OPENCV_IO_MAX_IMAGE_PIXELS` (e.g., `40_000_000`) at process startup before importing/decoding images.
  2. Before calling `cv2.imdecode` in `app.py:58-63` (and before `cv2.imread` in `cli.py:53,338`), inspect image header dimensions lazily via `PIL.Image.open` (with `Image.MAX_IMAGE_PIXELS = 40_000_000` and max side e.g. `8192 px`) without calling `.load()`, rejecting oversized images with `HTTP 400` / `QualityRejectionReason.INVALID_IMAGE`.

#### `MED-02` — Missing Host Header (`TrustedHostMiddleware`), Origin, and CSRF Protections
- **Locations:** `src/photo_fp/api/app.py:211-383`, `scripts/mark_ruler_points.py:500-551`.
- **Risk:** Local FastAPI services without `Host` validation are exposed to **DNS rebinding** (allowing an attacker-controlled domain resolving to `127.0.0.1` to list/extract/compare/delete templates or exfiltrate `data/samples/` photos via `mark_ruler_points.py`). Additionally, `POST /api/v1/extract` (`multipart/form-data`) accepts CORS simple cross-site POSTs.
- **Recommended Fix:**
  1. Add Starlette `TrustedHostMiddleware(allowed_hosts=["127.0.0.1", "localhost", "[::1]"])` to both apps (note: allow `testserver` only in tests or via config).
  2. Add middleware rejecting state-changing requests (`POST`, `DELETE`) when an `Origin` header is present and does not match the local origin (`http://127.0.0.1:<port>`, `http://localhost:<port>`).
  3. For stronger CSRF defense (if kept running long-term), require a per-process random token (`X-CSRF-Token` injected into the HTML page) on state-changing routes.
  4. Stop `scripts/mark_ruler_points.py` immediately after calibration is complete.

#### `MED-03` — Non-Loopback Bind Addresses Accepted Without Warning or Guard
- **Locations:** `src/photo_fp/config.py:135` (`PHOTO_FP_HOST`), `scripts/mark_ruler_points.py:560,572` (`--host`).
- **Risk:** Setting `PHOTO_FP_HOST=0.0.0.0` or `--host 0.0.0.0` exposes unauthenticated HTTP biometric APIs (no TLS, no login, no CSRF) to the LAN.
- **Recommended Fix:** Validate that `host` is in `{"127.0.0.1", "localhost", "::1"}` unless an explicit opt-in flag/env var (e.g., `PHOTO_FP_ALLOW_NON_LOOPBACK=1`) is set, and emit a prominent stderr warning if overridden.

---

### Low Findings

| ID | Location(s) | Issue | Recommended Fix |
| :--- | :--- | :--- | :--- |
| **`LOW-01`** | `src/photo_fp/storage.py:246-285`, `287-305` | `load_template()` does not verify `envelope.template_id == safe_id` (swapping `a.enc.json` to `b.enc.json` silently returns template `a`). `list_templates()` does not verify filename stem matches `envelope.template_id`. | In `load_template()`, raise `DecryptionError` if `envelope.template_id != safe_id`. In `list_templates()`, skip entries whose `template_id` does not match `path.name.removesuffix(self.ENVELOPE_SUFFIX)`. |
| **`LOW-02`** | `src/photo_fp/storage.py:100-103`, `148-156` | `load_or_create_key()` docstring says key file "must be 0600", but existing file permissions are never checked. `_atomic_write_bytes()` swallows `os.chmod(parent, dir_mode)` `OSError`. | On POSIX (`os.name == "posix"`), check `(os.stat(key_path).st_mode & 0o077) == 0` and raise `StorageError` (or warn) if group/other readable. Log/surface `chmod` failures where supported. |
| **`LOW-03`** | `src/photo_fp/storage.py:70-75`, `src/photo_fp/api/app.py:373` | `_validate_template_id()` and `DELETE /api/v1/templates/{template_id}` do not enforce `len(template_id) <= 128` (unlike `schemas.py:213` and `app.py:43-44`); overly long IDs could trigger `ENAMETOOLONG` (`OSError` → HTTP 500). | Add `len(template_id) > 128` check in `_validate_template_id()` raising `StorageError`, and `PathParam(..., max_length=128)` in `delete_template_endpoint`. |
| **`LOW-04`** | `src/photo_fp/api/app.py:298-303`, `src/photo_fp/features/service.py:82`, `src/photo_fp/schemas.py:213,218` | Invalid `template_id` (e.g., `../bad`) or `label` > 64 chars in `POST /api/v1/extract` raises uncaught Pydantic `ValidationError` → HTTP 500 + server traceback (no traversal occurs, only unhandled 500). | Validate `template_id` format/length and `label` length (`<= 64`) at the top of `extract_endpoint` and return HTTP 400. |
| **`LOW-05`** | `src/photo_fp/api/app.py:314,347,358,365,374`, `src/photo_fp/storage.py:153,155` | `StorageError` messages can include full local `key_path` and are echoed verbatim in HTTP 500 JSON responses. `get_store()` is outside `try` in `list`, `compare`, and `delete` endpoints (invalid env/key causes raw 500 + traceback). | Return generic client error messages for HTTP 500 (`"Template storage error."`) without filesystem paths, and wrap `get_store()` consistently. |
| **`LOW-06`** | `scripts/mark_ruler_points.py:521-528`, `531-549` | `GET /api/image/{filename}` and `POST /api/save` prevent path traversal, **but** do not restrict `target.suffix.lower() in SUPPORTED_EXTS`. Requesting `/api/image/ruler_points.json` serves the `0600` calibration JSON sitting inside `data/samples/`. | Add `if target.suffix.lower() not in SUPPORTED_EXTS: raise HTTPException(status_code=400, detail="Unsupported image type.")` in both endpoints. |
| **`LOW-07`** | `scripts/mark_ruler_points.py:33-39`, `531-549` | `SavePointRequest` floats accept `NaN`/`Infinity` by default, and `span_px <= 0.0` evaluates `False` for `NaN`, which would write non-standard JSON into `ruler_points.json`. | Add `model_config = ConfigDict(allow_inf_nan=False)` (or explicit `math.isfinite()` checks) on `SavePointRequest` / `save_point`. |
| **`LOW-08`** | `.gitignore:41-67` | `ruler_points.json` and `*.dng` are not explicitly listed (safe today only because they reside under `data/`). POSIX `.gitignore` globs are case-sensitive (`*.jpg` would not match `*.JPG` outside `data/`). | Add explicit `ruler_points.json`, `summary.json`, `auto_checks.json`, `*.dng`, and uppercase variants (`*.JPG`, `*.JPEG`, `*.PNG`, etc.) or a case-insensitive pre-commit scan. |
| **`LOW-09`** | `data/` (`0755`), `data/samples/*.jpg` (`0644`), `data/m2_outputs/*.png` (`0644`), `summary.json` (`0644`) | Biometric sample images, composite outputs, and JSON summaries are world-readable (`0644`) inside `0755` directories on multi-user systems (only `ruler_points.json` is `0600`, and `storage.py` enforces `0700`/`0600` for `templates/` and `keys/`). | Run `chmod 700 data data/samples data/m2_outputs data/m2_outputs_before data/m2_outputs_prev data/m2_ruler_auto_checks data/debug && chmod 600 data/samples/* data/m2_outputs/* data/m2_ruler_auto_checks/*` and set `0700`/`0600` when creating output dirs/files in `cli.py` and `verify_ruler_auto.py`. |
| **`LOW-10`** | `src/photo_fp/cli.py:385-398,421-426`, `scripts/verify_ruler_auto.py:156,161,178,181`, `scripts/mark_ruler_points.py:513-518` | Original sample filenames (e.g., finger labels embedded in filenames) and absolute/relative local paths are printed to stdout/stderr and written into `summary.json` / `auto_checks.json`. | Avoid pasting CLI/script stdout or JSON summaries into GitHub issues/PRs; consider redacting paths or keeping `uvicorn` access logging at `warning` / `--no-access-log` when handling real samples. |
| **`LOW-11`** | `src/photo_fp/api/app.py`, `scripts/mark_ruler_points.py` | Responses omit standard security headers (`Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`). | Add a small FastAPI middleware setting `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, and `Content-Security-Policy: default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; frame-ancestors 'none'`. |
| **`LOW-12`** | `pyproject.toml:7-8,11,27`, `src/photo_fp/config.py:111`, `README.md:1-6` | (a) `StarletteDeprecationWarning`: `httpx` with `starlette.testclient` is deprecated in favor of `httpx2`. (b) `license = { text = ... }` uses legacy table syntax instead of an SPDX string (PEP 639). (c) Version/doc drift: `pyproject.toml` says `0.1.0`/M1 while `__init__.py` says `0.2.0`/M2; `config.py:111` docstring says `PHOTO_FP_STUB_MODE` defaults to `true` while `L130` defaults to `"false"`. | Switch dev dep to `httpx2` when supported by `fastapi`/`starlette`; update `license` to SPDX (e.g., `LicenseRef-Internal-Research-Prototype` or chosen OSI SPDX ID) + `license-files`; sync `pyproject.toml` version/description, `README.md`, and `config.py:111`. |

---

### Informational Notes

- **`INFO-01` (Safe Deletion on SSD / APFS):** `EncryptedTemplateStore.delete_template()` (`storage.py:315`) only unlinks the `.enc.json` file. Due to SSD wear-leveling, APFS copy-on-write, and Time Machine local snapshots, physical erasure cannot be guaranteed by `unlink()`. For true erasure (crypto-shredding), destroy/rotate the AES-256 key (`PHOTO_FP_KEY_B64` or `data/keys/photo_fp.key`) and exclude `data/keys/` from backups/Time Machine/cloud sync (iCloud Drive, Dropbox, etc.).
- **`INFO-02` (Key Co-location):** When `PHOTO_FP_KEY_B64` is unset, the fallback key is stored at `data/keys/photo_fp.key` in the same parent tree as `data/templates/`. Any full backup or compromise of `data/` exposes both key and ciphertext. Prefer setting `PHOTO_FP_KEY_B64` from an OS secret store (e.g., macOS Keychain) for real biometric templates.
- **`INFO-03` (Multipart Temp Spooling):** Starlette/`python-multipart` uses `SpooledTemporaryFile`, so uploaded photos larger than 1 MiB are temporarily written **unencrypted** to the OS temp directory (e.g., `/var/folders/...` on macOS) before `extract_endpoint` reads them. Ensure macOS FileVault (full-disk encryption) is enabled.
- **`INFO-04` (Overwrite & Directory `fsync`):** `save_template()` silently overwrites an existing `<template_id>.enc.json` if reused; `_atomic_write_bytes()` calls `os.fsync()` on the temp file fd, not the parent directory fd after `os.replace()`. Acceptable for a local research prototype; add `overwrite=False` option if accidental overwrite prevention is desired.
- **`INFO-05` (In-Memory Plaintext):** Decrypted templates exist as immutable CPython `bytes`/`str` objects and cannot be deterministically wiped from RAM. Acceptable for local prototype; avoid core dumps (`ulimit -c 0`) when running with real samples.
- **`INFO-06` (Offline Developer Helper Scripts):** `scripts/verify_ruler_auto.py` and `scripts/mark_ruler_points.py` operate directly on local `data/samples/` without a `--consent` CLI flag / UI checkbox. Only run them on already-consented local images.
- **`INFO-07` (Dependency Lockfile & `.DS_Store`):** `pyproject.toml:12-28` uses open `>=` lower-bound specifiers without upper bounds or hash pinning; consider exporting a pinned lockfile for reproducibility. `./.DS_Store` and `./src/.DS_Store` exist on disk (ignored by `.gitignore:76`).
- **`INFO-08` (Future M3 External Matcher Binaries):** Before integrating **SourceAFIS (Java JAR)** or **NIST NBIS (`mindtct`/`bozorth3`)** in M3: pin SHA-256 checksums, verify licenses in `docs/LICENSES.md`, invoke subprocesses strictly with `shell=False` and explicit argument lists (no shell interpolation), use `0700` temp directories with `try/finally` cleanup, and verify zero outbound network activity.

---

## Pre-GitHub-Push Checklist

Run these steps **before** your first `git commit` / `git push`:

- [ ] **Remove stray `.DS_Store` files** (optional cleanup; already ignored):
  `rm -f .DS_Store src/.DS_Store`
- [ ] **Initialize git & inspect staged files before committing:**
  ```bash
  git init
  git status --ignored -s
  git add .
  git diff --cached --stat
  ```
- [ ] **Verify ZERO files from `data/`, `.venv/`, `*.key`, `*.pem`, `.env`, `ruler_points.json`, or images/templates are staged:**
  ```bash
  git diff --cached --name-only | grep -iE '(^data/|^\.venv|\.env|\.key$|\.pem$|\.enc\.json$|ruler_points\.json|\.(jpg|jpeg|jpe|png|bmp|dib|tif|tiff|webp|heic|heif|dng|raw|wsq|min|xyt|tpl|iso19794|fmr|ansi378)$)' && echo "STOP: SENSITIVE FILE STAGED" || echo "OK: No biometric/secret files staged"
  ```
- [ ] **Run a final secret scan on staged diff** (e.g., `gitleaks detect --no-git` or `trufflehog` if installed, or grep for key prefixes):
  ```bash
  git diff --cached | grep -iE '(AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_|sk-[A-Za-z0-9]{20,}|BEGIN .*PRIVATE KEY|PHOTO_FP_KEY_B64=.+)' && echo "STOP: POSSIBLE SECRET" || echo "OK: No secret patterns in staged diff"
  ```
- [ ] **Verify tests pass:** `.venv/bin/pytest -q` (currently `15 passed, 1 warning`).
- [ ] **Tighten local `data/` permissions** (`LOW-09`) if on a shared machine:
  `chmod 700 data data/samples data/m2_outputs data/m2_outputs_before data/m2_outputs_prev data/m2_ruler_auto_checks data/debug`
- [ ] **Do not paste `data/m2_outputs/summary.json`, `data/m2_ruler_auto_checks/auto_checks.json`, or composite PNGs** into GitHub issues, PRs, or README screenshots unless using synthetic non-biometric test patterns.
- [ ] **Track code hardening fixes** (`MED-01`, `MED-02`, `MED-03`, and `LOW-01`–`LOW-12`) in follow-up commits / milestone M3 backlog.
