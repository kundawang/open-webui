"""At-rest sealing for funding-connection credentials.

Provider API keys are secrets owned by the funding department.  They are
encrypted before being written to the delegation tables and only decrypted
inside the provider client immediately before a server-to-provider call.
Plaintext keys are never serialized into API responses.

The sealed token format is ``v1.<urlsafe_b64(nonce || ciphertext)>`` using
AES-256-GCM.  The 32-byte key is derived with SHA-256 from
``DELEGATION_SECRET_KEY`` (falling back to Open WebUI's ``WEBUI_SECRET_KEY``),
so an existing deployment needs no extra configuration.
"""

from __future__ import annotations

import base64
import hashlib
import os
import threading

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

_PREFIX = 'v1'
_NONCE_BYTES = 12

_lock = threading.Lock()
_aesgcm: AESGCM | None = None
_key_fingerprint: str | None = None


def _derived_key() -> bytes:
    secret = (
        os.getenv('DELEGATION_SECRET_KEY')
        or os.getenv('WEBUI_SECRET_KEY')
        or 'delegation-insecure-default-key-change-me'
    )
    return hashlib.sha256(('open-webui-delegation/v1:' + secret).encode('utf-8')).digest()


def _cipher() -> AESGCM:
    global _aesgcm, _key_fingerprint
    key = _derived_key()
    fingerprint = hashlib.sha256(key).hexdigest()[:12]
    with _lock:
        if _aesgcm is None or _key_fingerprint != fingerprint:
            _aesgcm = AESGCM(key)
            _key_fingerprint = fingerprint
        return _aesgcm


def seal_secret(plaintext: str) -> str:
    """Encrypt *plaintext* and return a versioned, URL-safe sealed token."""
    if plaintext is None:
        raise ValueError('cannot seal None')
    aes = _cipher()
    nonce = os.urandom(_NONCE_BYTES)
    ciphertext = aes.encrypt(nonce, plaintext.encode('utf-8'), associated_data=None)
    blob = base64.urlsafe_b64encode(nonce + ciphertext).decode('ascii')
    return f'{_PREFIX}.{blob}'


def open_secret(token: str) -> str:
    """Decrypt a token produced by :func:`seal_secret`."""
    if not token or not token.startswith(_PREFIX + '.'):
        raise ValueError('malformed sealed secret token')
    try:
        raw = base64.urlsafe_b64decode(token.split('.', 1)[1].encode('ascii'))
    except Exception as exc:  # pragma: no cover - defensive
        raise ValueError('malformed sealed secret token') from exc
    if len(raw) < _NONCE_BYTES + 16:
        raise ValueError('malformed sealed secret token')
    nonce, ciphertext = raw[:_NONCE_BYTES], raw[_NONCE_BYTES:]
    try:
        return _cipher().decrypt(nonce, ciphertext, associated_data=None).decode('utf-8')
    except InvalidTag as exc:
        raise ValueError('sealed secret could not be decrypted (wrong key or tampered data)') from exc


def mask_secret(plaintext: str | None) -> str:
    """Return a non-reversible display mask such as ``sk-****0001``."""
    if not plaintext:
        return ''
    if len(plaintext) <= 6:
        return '****'
    head = plaintext[:3]
    tail = plaintext[-4:]
    return f'{head}****{tail}'


def key_fingerprint() -> str:
    """Non-secret fingerprint of the active sealing key (for diagnostics)."""
    return _key_fingerprint or hashlib.sha256(_derived_key()).hexdigest()[:12]
