"""Central configuration for Photo-Fingerprint (Agent 1 - Architect).

All thresholds, storage locations, security settings, and local API defaults
live here as the single source of truth. Override paths or keys via environment
variables rather than hardcoding secrets.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_TEMPLATE_DIR = DEFAULT_DATA_DIR / "templates"
DEFAULT_KEY_FILE = DEFAULT_DATA_DIR / "keys" / "photo_fp.key"


@dataclass(frozen=True)
class QualityThresholds:
    """Image and ridge quality gate thresholds.

    Images failing these thresholds MUST be rejected with concrete
    ``QualityRejectionReason`` codes rather than fabricating ridge details.
    """

    min_image_width: int = 320
    min_image_height: int = 320
    min_blur_variance: float = 80.0
    max_glare_fraction: float = 0.08
    min_mean_brightness: float = 35.0
    max_mean_brightness: float = 225.0
    max_underexposed_fraction: float = 0.45
    max_overexposed_fraction: float = 0.25
    min_capture_quality_score: float = 40.0
    min_enhancement_quality_score: float = 35.0
    min_minutiae_count: int = 8
    max_upload_bytes: int = 15 * 1024 * 1024  # 15 MiB


@dataclass(frozen=True)
class NormalizationConfig:
    """Standard biometric image normalization targets."""

    target_ppi: int = 500
    expected_ridge_wavelength_px_at_500ppi: float = 9.0
    min_ridge_wavelength_px: float = 3.0
    max_ridge_wavelength_px: float = 40.0
    mirror_contactless_to_contact: bool = True
    invert_ridge_polarity_if_needed: bool = True
    min_cropped_side_px: int = 128


@dataclass(frozen=True)
class MatcherConfig:
    """Thresholds for template comparison decisions."""

    default_match_threshold: float = 0.65
    inconclusive_margin: float = 0.10


@dataclass(frozen=True)
class StorageConfig:
    """Encrypted-at-rest template storage settings."""

    template_dir: Path = DEFAULT_TEMPLATE_DIR
    key_env_var: str = "PHOTO_FP_KEY_B64"
    key_file_path: Path = DEFAULT_KEY_FILE
    encryption_algorithm: str = "AES-256-GCM"
    key_file_mode: int = 0o600
    template_file_mode: int = 0o600
    dir_mode: int = 0o700
    require_consent: bool = True


@dataclass(frozen=True)
class ApiConfig:
    """Local FastAPI server defaults."""

    host: str = "127.0.0.1"
    port: int = 8000
    allow_stub_mode: bool = True


@dataclass(frozen=True)
class AppConfig:
    """Root application configuration."""

    quality: QualityThresholds = field(default_factory=QualityThresholds)
    normalization: NormalizationConfig = field(default_factory=NormalizationConfig)
    matcher: MatcherConfig = field(default_factory=MatcherConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    api: ApiConfig = field(default_factory=ApiConfig)
    stub_mode: bool = False
    liveness_detection_enabled: bool = False


def load_config(
    *,
    template_dir: Path | None = None,
    key_file_path: Path | None = None,
    stub_mode: bool | None = None,
) -> AppConfig:
    """Load application configuration from defaults and environment variables.

    Recognized environment variables:
    - ``PHOTO_FP_TEMPLATE_DIR``: directory for encrypted ``*.enc.json`` files.
    - ``PHOTO_FP_KEY_FILE``: path to local untracked 0600 key file.
    - ``PHOTO_FP_KEY_B64``: base64-encoded 32-byte AES-256 key (preferred over file).
    - ``PHOTO_FP_STUB_MODE``: ``"1"``/``"true"`` to run M1 stubs (default ``true``).
    - ``PHOTO_FP_HOST`` / ``PHOTO_FP_PORT``: local server bind address.
    """

    env_template_dir = os.getenv("PHOTO_FP_TEMPLATE_DIR")
    resolved_template_dir = (
        Path(template_dir)
        if template_dir is not None
        else Path(env_template_dir) if env_template_dir else DEFAULT_TEMPLATE_DIR
    )

    env_key_file = os.getenv("PHOTO_FP_KEY_FILE")
    resolved_key_file = (
        Path(key_file_path)
        if key_file_path is not None
        else Path(env_key_file) if env_key_file else DEFAULT_KEY_FILE
    )

    if stub_mode is None:
        env_stub = os.getenv("PHOTO_FP_STUB_MODE", "false").strip().lower()
        resolved_stub = env_stub in {"1", "true", "yes", "on"}
    else:
        resolved_stub = stub_mode

    host = os.getenv("PHOTO_FP_HOST", "127.0.0.1")
    port_raw = os.getenv("PHOTO_FP_PORT", "8000")
    try:
        port = int(port_raw)
    except ValueError:
        port = 8000

    return AppConfig(
        storage=StorageConfig(
            template_dir=resolved_template_dir,
            key_file_path=resolved_key_file,
        ),
        api=ApiConfig(host=host, port=port),
        stub_mode=resolved_stub,
        liveness_detection_enabled=False,
    )
