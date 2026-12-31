"""Encrypted-at-rest template storage (Agent 1 - Architect).

Security properties:
- Uses AES-256-GCM (``cryptography.hazmat.primitives.ciphers.aead.AESGCM``)
  with a fresh cryptographically random 96-bit nonce per save.
- Binds envelope metadata (version, algorithm, template_id, timestamp,
  consent_confirmed, key_id) as Authenticated Associated Data (AAD) so outer
  fields cannot be tampered with or swapped across files.
- Stores ONLY ciphertext inside ``ciphertext_b64``; minutiae, dimensions,
  quality scores, and ``source_finger_label`` never appear in plaintext on disk.
- Enforces ``consent_confirmed=True`` before persisting any template.
- Writes files atomically (temporary sibling file + ``os.replace``) with
  ``0600`` permissions (and ``0700`` on directories).
- Never logs raw keys, plaintext templates, or minutiae coordinates.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import tempfile
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from photo_fp.config import StorageConfig
from photo_fp.schemas import (
    ENVELOPE_SCHEMA_VERSION,
    EncryptedTemplateEnvelope,
    FingerprintTemplate,
    TemplateSummary,
)


class StorageError(RuntimeError):
    """Base error for encrypted template storage operations."""


class ConsentRequiredError(StorageError):
    """Raised when attempting to persist a template without confirmed consent."""


class TemplateNotFoundError(StorageError):
    """Raised when a requested template ID does not exist in storage."""


class DecryptionError(StorageError):
    """Raised when decryption or AAD authentication fails."""


def generate_key_bytes() -> bytes:
    """Generate a cryptographically random 256-bit AES key."""
    return AESGCM.generate_key(bit_length=256)


def generate_key_b64() -> str:
    """Generate a base64-encoded 256-bit AES key suitable for ``PHOTO_FP_KEY_B64``."""
    return base64.b64encode(generate_key_bytes()).decode("ascii")


def _compute_key_id(key: bytes) -> str:
    """Return a non-secret 16-hex-char SHA-256 prefix identifying a key."""
    return hashlib.sha256(key).hexdigest()[:16]


def _validate_template_id(template_id: str) -> str:
    """Prevent path traversal and oversized names via template identifiers."""
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_")
    if not template_id or len(template_id) > 128 or not set(template_id).issubset(allowed):
        raise StorageError(
            "Invalid template_id: 1-128 chars, only ASCII alphanumerics, '-', '_' are allowed."
        )
    return template_id


def _build_aad(
    *,
    envelope_version: str,
    algorithm: str,
    template_id: str,
    created_at_utc: str,
    consent_confirmed: bool,
    key_id: str,
) -> bytes:
    payload = {
        "envelope_version": envelope_version,
        "algorithm": algorithm,
        "template_id": template_id,
        "created_at_utc": created_at_utc,
        "consent_confirmed": consent_confirmed,
        "key_id": key_id,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _atomic_write_bytes(target_path: Path, data: bytes, mode: int, dir_mode: int) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(target_path.parent, dir_mode)
    except OSError:
        pass

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.",
        suffix=".tmp",
        dir=str(target_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def load_or_create_key(config: StorageConfig, *, create_if_missing: bool = True) -> bytes:
    """Load the 32-byte AES-256 key from env var or local untracked 0600 key file.

    Precedence:
    1. Environment variable ``config.key_env_var`` (default ``PHOTO_FP_KEY_B64``).
    2. Local file ``config.key_file_path`` (must be 0600; created if missing when
       ``create_if_missing=True``).
    """
    env_b64 = os.getenv(config.key_env_var)
    if env_b64:
        try:
            key = base64.b64decode(env_b64.strip(), validate=True)
        except Exception as exc:
            raise StorageError(f"Environment variable {config.key_env_var} is not valid base64.") from exc
        if len(key) != 32:
            raise StorageError(
                f"Environment variable {config.key_env_var} must decode to 32 bytes (AES-256)."
            )
        return key

    key_path = config.key_file_path
    if key_path.exists():
        try:
            mode = os.stat(key_path).st_mode & 0o777
        except OSError as exc:
            raise StorageError("Failed to inspect encryption key file permissions.") from exc
        if (mode & 0o077) != 0:
            raise StorageError(
                f"Encryption key file permissions are too permissive ({oct(mode)}); expected 0o600."
            )
        raw = key_path.read_text(encoding="ascii").strip()
        try:
            key = base64.b64decode(raw, validate=True)
        except Exception as exc:
            raise StorageError(f"Key file {key_path} is not valid base64.") from exc
        if len(key) != 32:
            raise StorageError(f"Key file {key_path} must decode to 32 bytes (AES-256).")
        return key

    if not create_if_missing:
        raise StorageError(
            f"Encryption key not found in env {config.key_env_var} or key file {key_path}."
        )

    key = generate_key_bytes()
    encoded = base64.b64encode(key).decode("ascii").encode("ascii")
    _atomic_write_bytes(key_path, encoded, mode=config.key_file_mode, dir_mode=config.dir_mode)
    return key


class EncryptedTemplateStore:
    """AES-256-GCM encrypted local filesystem store for ``FingerprintTemplate``."""

    ENVELOPE_SUFFIX = ".enc.json"

    def __init__(self, config: StorageConfig, key: bytes | None = None) -> None:
        self._config = config
        if key is not None:
            if len(key) != 32:
                raise StorageError("AES-256 key must be exactly 32 bytes.")
            self._key = key
        else:
            self._key = load_or_create_key(config, create_if_missing=True)
        self._key_id = _compute_key_id(self._key)
        self._aesgcm = AESGCM(self._key)

    @property
    def template_dir(self) -> Path:
        return self._config.template_dir

    @property
    def key_id(self) -> str:
        return self._key_id

    def _path_for(self, template_id: str) -> Path:
        safe_id = _validate_template_id(template_id)
        return self._config.template_dir / f"{safe_id}{self.ENVELOPE_SUFFIX}"

    def save_template(self, template: FingerprintTemplate) -> TemplateSummary:
        """Encrypt and atomically persist a template. Rejects unconsented templates."""
        if self._config.require_consent and not template.consent_confirmed:
            raise ConsentRequiredError(
                "Consent must be explicitly confirmed (consent_confirmed=True) before saving a template."
            )

        safe_id = _validate_template_id(template.template_id)
        plaintext = template.model_dump_json().encode("utf-8")
        nonce = secrets.token_bytes(12)  # 96-bit random nonce recommended for GCM
        aad = _build_aad(
            envelope_version=ENVELOPE_SCHEMA_VERSION,
            algorithm="AES-256-GCM",
            template_id=safe_id,
            created_at_utc=template.created_at_utc,
            consent_confirmed=True,
            key_id=self._key_id,
        )
        ciphertext = self._aesgcm.encrypt(nonce, plaintext, aad)

        envelope = EncryptedTemplateEnvelope(
            envelope_version=ENVELOPE_SCHEMA_VERSION,
            algorithm="AES-256-GCM",
            template_id=safe_id,
            created_at_utc=template.created_at_utc,
            consent_confirmed=True,
            key_id=self._key_id,
            nonce_b64=base64.b64encode(nonce).decode("ascii"),
            aad_b64=base64.b64encode(aad).decode("ascii"),
            ciphertext_b64=base64.b64encode(ciphertext).decode("ascii"),
        )

        target_path = self._path_for(safe_id)
        _atomic_write_bytes(
            target_path,
            envelope.model_dump_json(indent=2).encode("utf-8"),
            mode=self._config.template_file_mode,
            dir_mode=self._config.dir_mode,
        )

        return TemplateSummary(
            template_id=envelope.template_id,
            created_at_utc=envelope.created_at_utc,
            consent_confirmed=envelope.consent_confirmed,
            algorithm=envelope.algorithm,
            envelope_version=envelope.envelope_version,
            key_id=envelope.key_id,
        )

    def load_template(self, template_id: str) -> FingerprintTemplate:
        """Load, authenticate, and decrypt a stored template by ID."""
        path = self._path_for(template_id)
        if not path.is_file():
            raise TemplateNotFoundError(f"Template not found: {template_id}")

        try:
            envelope = EncryptedTemplateEnvelope.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise DecryptionError(f"Corrupt encrypted envelope for template {template_id}.") from exc

        if envelope.template_id != template_id:
            raise DecryptionError(f"Envelope template_id mismatch detected for template {template_id}.")

        expected_aad = _build_aad(
            envelope_version=envelope.envelope_version,
            algorithm=envelope.algorithm,
            template_id=envelope.template_id,
            created_at_utc=envelope.created_at_utc,
            consent_confirmed=envelope.consent_confirmed,
            key_id=envelope.key_id,
        )
        try:
            stored_aad = base64.b64decode(envelope.aad_b64, validate=True)
            nonce = base64.b64decode(envelope.nonce_b64, validate=True)
            ciphertext = base64.b64decode(envelope.ciphertext_b64, validate=True)
        except Exception as exc:
            raise DecryptionError(f"Invalid base64 encoding in envelope for {template_id}.") from exc

        if stored_aad != expected_aad:
            raise DecryptionError(f"Envelope metadata tampering detected for template {template_id}.")

        try:
            plaintext = self._aesgcm.decrypt(nonce, ciphertext, expected_aad)
        except InvalidTag as exc:
            raise DecryptionError(
                f"Failed to decrypt template {template_id}: wrong key or modified ciphertext."
            ) from exc

        try:
            return FingerprintTemplate.model_validate_json(plaintext.decode("utf-8"))
        except Exception as exc:
            raise DecryptionError(f"Decrypted template payload invalid for {template_id}.") from exc

    def list_templates(self) -> list[TemplateSummary]:
        """List non-biometric metadata summaries for all stored encrypted templates."""
        if not self._config.template_dir.exists():
            return []

        summaries: list[TemplateSummary] = []
        for path in sorted(self._config.template_dir.glob(f"*{self.ENVELOPE_SUFFIX}")):
            try:
                envelope = EncryptedTemplateEnvelope.model_validate_json(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            expected_stem = path.name[: -len(self.ENVELOPE_SUFFIX)]
            if envelope.template_id != expected_stem:
                continue
            summaries.append(
                TemplateSummary(
                    template_id=envelope.template_id,
                    created_at_utc=envelope.created_at_utc,
                    consent_confirmed=envelope.consent_confirmed,
                    algorithm=envelope.algorithm,
                    envelope_version=envelope.envelope_version,
                    key_id=envelope.key_id,
                )
            )
        return summaries

    def delete_template(self, template_id: str) -> bool:
        """Delete an encrypted template file. Returns True if removed, False if absent."""
        path = self._path_for(template_id)
        if not path.exists():
            return False
        path.unlink()
        return True
