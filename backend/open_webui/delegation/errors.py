"""Typed errors for the delegation boundary.

Each error carries a stable machine-readable ``code`` and the HTTP status the
router should return.  Codes are asserted by the end-to-end verification.
"""

from __future__ import annotations


class DelegationError(Exception):
    def __init__(self, code: str, message: str, http_status: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = http_status


# Authorization / state codes
ADMIN_REQUIRED = 'ADMIN_REQUIRED'
NOT_AUTHENTICATED = 'NOT_AUTHENTICATED'
RUNNER_FORBIDDEN = 'RUNNER_FORBIDDEN'
CREATOR_FORBIDDEN = 'CREATOR_FORBIDDEN'
ASSISTANT_NOT_FOUND = 'ASSISTANT_NOT_FOUND'
CONNECTION_NOT_FOUND = 'CONNECTION_NOT_FOUND'
ASSISTANT_PENDING = 'ASSISTANT_PENDING_APPROVAL'
ASSISTANT_REJECTED = 'ASSISTANT_REJECTED'
ASSISTANT_REVOKED = 'ASSISTANT_REVOKED'
ASSISTANT_NOT_APPROVED = 'ASSISTANT_NOT_APPROVED'
CONNECTION_DISABLED = 'CONNECTION_DISABLED'
CONNECTION_CREDENTIAL_UNAVAILABLE = 'CONNECTION_CREDENTIAL_UNAVAILABLE'
MODEL_NOT_ALLOWED = 'MODEL_NOT_ALLOWED_ON_CONNECTION'
RUN_NOT_FOUND = 'RUN_NOT_FOUND'
RUN_NOT_CANCELLABLE = 'RUN_NOT_CANCELLABLE'
INVALID_REQUEST = 'INVALID_REQUEST'
PROVIDER_ERROR = 'PROVIDER_ERROR'
PROVIDER_TIMEOUT = 'PROVIDER_TIMEOUT'
RUN_CANCELLED = 'RUN_CANCELLED'
