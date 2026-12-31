# Photo-Fingerprint (M1 Architecture Skeleton)

Local research prototype for contactless fingerprint extraction and matching from a high-quality photo of one finger.

> **Status: Milestone M1 (Stub Skeleton)**
> - End-to-end architecture contracts, encrypted storage (`AES-256-GCM`), CLI runner, FastAPI upload UI, and smoke tests are wired and runnable.
> - **All biometric processing stages (`capture`, `enhancement`, `features`) currently run clearly marked M1 stubs.** They do **not** extract real fingerprint ridges or real minutiae yet.
> - **NO Liveness Detection:** Anti-spoofing / presentation attack detection is **not implemented yet**. Do not use this prototype for authentication or access control.
> - **100% Local:** No biometric images or templates are sent to any external service.
> - **Consent Only:** Only use photos of your own fingers (with explicit consent) or properly licensed public datasets. Never commit images, templates, or encryption keys to git.

## Documentation
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — folder layout, file-ownership table (Agents 1–7), data flow, array conventions, template format, quality rejection codes, encryption envelope
- [docs/LICENSES.md](docs/LICENSES.md) — exact installed Python 3.11 package versions/licenses + evaluation notes for SourceAFIS and NIST NBIS
- [docs/SECURITY.md](docs/SECURITY.md) — encryption at rest, consent gating, deletion, no-biometric-logging rules, and no-liveness notice

## Quickstart (Python 3.11)

```bash
# Activate local virtual environment
source .venv/bin/activate

# Run smoke tests
pytest -v

# Run CLI M1 end-to-end demo using a generated NON-biometric synthetic test pattern
photo-fp extract --synthetic-test-pattern --consent --save --template-id demo_a
photo-fp list
photo-fp compare demo_a demo_a
photo-fp delete demo_a

# Run local FastAPI UI (localhost only!)
uvicorn photo_fp.api.app:app --host 127.0.0.1 --port 8000
```

## Key Management

Templates are encrypted using **AES-256-GCM** via `cryptography`:
- Preferred: set `PHOTO_FP_KEY_B64` in your environment to a base64-encoded 32-byte key.
- Fallback: a local untracked key file (`data/keys/photo_fp.key` by default) is generated automatically with `0600` permissions.
- All `data/`, `*.key`, `*.enc.json`, image formats, templates, and logs are excluded in `.gitignore`.
