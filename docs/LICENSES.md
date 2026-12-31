# Dependency & License Verification

Verified directly from installed `.venv` (`Python 3.11.16`) via `importlib.metadata`.

> **Note:** No heavy ML frameworks (e.g., PyTorch, TensorFlow) are installed in M1. All dependencies run locally with no telemetry or external biometric API calls.

## Installed Packages (Verified via `importlib.metadata`)

| Package | Version | Verified License |
| :--- | :--- | :--- |
| `annotated-doc` | `0.0.7` | MIT |
| `annotated-types` | `0.9.0` | MIT |
| `anyio` | `4.17.0` | MIT |
| `certifi` | `2026.11.20` | MPL-2.0 |
| `cffi` | `2.1.1` | MIT-0 |
| `click` | `8.5.1` | BSD-3-Clause |
| `cryptography` | `51.0.1` | Apache-2.0 OR BSD-3-Clause |
| `fastapi` | `0.170.9` | MIT |
| `h11` | `0.16.0` | MIT |
| `httpcore` | `1.0.9` | BSD-3-Clause |
| `httpx` | `0.29.0` | BSD-3-Clause |
| `idna` | `3.22` | BSD-3-Clause |
| `ImageIO` | `2.39.0` | BSD-2-Clause |
| `iniconfig` | `2.3.1` | MIT |
| `lazy-loader` | `0.6` | BSD-3-Clause |
| `networkx` | `3.6.1` | BSD-3-Clause |
| `numpy` | `2.4.6` | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| `opencv-python-headless` | `5.1.0.95` | Apache-2.0 |
| `opentelemetry-api` | `1.46.2` | Apache-2.0 |
| `packaging` | `26.4` | Apache-2.0 OR BSD-2-Clause |
| `photo-fp` | `0.1.0` | Internal Research Prototype (local editable install) |
| `pillow` | `13.0.0` | MIT-CMU |
| `pip` | `26.3.1` | MIT |
| `pluggy` | `1.7.0` | MIT |
| `pycparser` | `3.12` | BSD-3-Clause |
| `pydantic` | `2.14.4` | MIT |
| `pydantic_core` | `2.50.5` | MIT |
| `Pygments` | `2.21.1` | BSD-2-Clause |
| `pytest` | `9.2.0` | MIT |
| `python-multipart` | `0.0.37` | Apache-2.0 |
| `scikit-image` | `0.26.0` | BSD-3-Clause (verified in `License` header + OSI BSD classifier) |
| `scipy` | `1.17.1` | BSD-3-Clause (verified in `License` text + OSI BSD classifier) |
| `setuptools` | `84.0.0` | MIT |
| `starlette` | `1.11.2` | BSD-3-Clause |
| `tifffile` | `2026.3.3` | BSD-3-Clause |
| `typing-inspection` | `0.4.5` | MIT |
| `typing_extensions` | `4.16.0` | PSF-2.0 |
| `uvicorn` | `0.58.0` | BSD-3-Clause |

---

## Candidate Real-Matcher Libraries (Evaluation Notes for M2–M4, NOT Installed in M1)

These are documented here for Agent 4 (`src/photo_fp/features/`) to verify explicitly before adoption:

1. **SourceAFIS (Java / .NET)**
   - **License:** Apache-2.0 (official upstream Java and .NET implementations by Robert Vazan).
   - **Important distinction:** Official SourceAFIS is maintained in **Java** (and a .NET port). Any third-party Python wrapper or port on PyPI is **unofficial** and must be individually verified for license, maintenance status, security, and template compatibility before installation. Calling the official Java CLI/JAR locally via subprocess (or evaluating it alongside NBIS) avoids trusting unvetted wrappers.
   - **Caveat:** SourceAFIS is tuned for 500 PPI **contact** fingerprint images; contactless photos require proper mirroring, polarity normalization, scale calibration to 500 PPI, and ridge enhancement first.

2. **NIST NBIS (`mindtct`, `bozorth3`, `nfiq` / NFIQ2)**
   - **License / Status:** U.S. Government public domain (NIST Biometric Image Software — export/usage terms should still be checked in the downloaded NIST release package).
   - **Capabilities:**
     - `mindtct`: minutiae extractor outputting `.xyt` / `.min` files from 500 PPI grayscale images.
     - `bozorth3`: minutiae-based matcher comparing `.xyt` templates.
     - `nfiq` (or newer NFIQ2, check Apache-2.0/public domain terms in release): fingerprint image quality scorer (designed for contact prints; must be validated empirically on contactless photos).
   - **Caveat:** Building NBIS on Apple Silicon macOS may require minor C compiler flag adjustments; verify exact build & license files directly from the official NIST archive before use.

3. **Pure Python / OpenCV / scikit-image Baseline**
   - Uses already-installed permissive packages (`opencv-python-headless`, `numpy`, `scipy`, `scikit-image`).
   - Good fallback baseline for M2/M3 experimentation (e.g., ridge thinning + crossing-number minutiae + geometric/RANSAC matching), though typically less accurate than SourceAFIS/NBIS without careful tuning.

4. **Dataset Licensing Reminder**
   - Any external contactless fingerprint dataset (e.g., PolyU, ISPFD, etc.) MUST have its dataset license and consent/IRB terms verified and recorded here before downloading or running experiments. **Never commit raw datasets or biometric images to git.**
