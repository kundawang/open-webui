"""Restricted inference delegation for admin-approved published assistants.

This package implements a server-side delegation boundary:

* Department-funded **connections** hold provider base URLs and encrypted keys.
  They are registered by administrators and never returned to runners.
* **Published assistants** are created by employees and pin exactly one
  connection + one model (plus saved behaviour).  They are only runnable after
  an administrator approves them.
* Every inference is recorded as a **run** that snapshots the *actual*
  funding connection, model, creator and runner identities plus provider
  usage, so billing can be attributed to the real funding connection.

The three trust decisions are deliberately separate (see ``permissions.py``):

1. creator management rights over the assistant;
2. runner rights to invoke an approved, currently valid publication;
3. underlying-connection / model rights (active funded connection, decryptable
   credential, model inside the connection's allow-list).
"""

from open_webui.delegation.models import (
    AUDIT_ACTIONS,
    RUN_STATUSES,
    STATUS_APPROVED,
    STATUS_PENDING,
    STATUS_REJECTED,
    STATUS_REVOKED,
    TERMINAL_RUN_STATUSES,
    DelegationAssistant,
    DelegationAuditLog,
    DelegationConnection,
    DelegationRun,
)

__all__ = [
    'AUDIT_ACTIONS',
    'RUN_STATUSES',
    'STATUS_APPROVED',
    'STATUS_PENDING',
    'STATUS_REJECTED',
    'STATUS_REVOKED',
    'TERMINAL_RUN_STATUSES',
    'DelegationAssistant',
    'DelegationAuditLog',
    'DelegationConnection',
    'DelegationRun',
]
