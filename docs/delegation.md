# Restricted Inference Delegation

Server-side **restricted inference delegation** for department-funded model
quota. A department registers funded provider connections (base URL + sealed
key + allow-listed models). Employees publish assistants that are pinned to
exactly one connection and one model. Once an administrator approves an
assistant, any authenticated company user may run it — but only through the
server-side pin; runners never see the funding credential, cannot change the
base URL/model/connection, cannot copy the configuration to borrow quota, and
cannot call the underlying provider directly.

The implementation lives in `backend/open_webui/delegation/` and is mounted by
`backend/open_webui/main.py` at `/api/v1/delegation`.

## Why three permission decisions are separate

| Decision | Principal checked | Enforced by | What it permits |
|---|---|---|---|
| Creator rights | assistant `creator_id` vs caller | `permissions.check_creator_management` | Edit/delete the assistant (creator or admin only) |
| Runner rights | authenticated user role | `permissions.check_runner` + live approval gate | Invoke an **approved, currently valid** assistant |
| Underlying-model rights | funding connection + pinned model | `permissions.check_connection_pin` | Call the provider only on an active connection whose allow-list contains the pinned model, with a sealed credential |

A run record snapshots all three identities independently: `creator_id`
(the employee who published), `runner_id` (the user who invoked), and
`connection_id`/`provider_base_url`/`model` (the **actual** funding path used).
The per-check result is stored in `delegation_run.authz_detail`.

## Data model

* `delegation_connection` — funded provider connection: `base_url`,
  `api_key_encrypted` (AES-256-GCM, versioned `v1.` token),
  `api_key_masked` for display, `allowed_models` (the underlying-model
  permission), owner/status.
* `delegation_assistant` — published assistant: creator, the pin
  (`connection_id` + `model`), saved behaviour (`system_prompt`, temperature,
  `max_tokens`), and the approval state machine
  `pending → approved → revoked` (plus `rejected`), with approver/timestamps/
  reason and a `version` bumped on every edit (an edit to an approved
  assistant returns it to `pending`).
* `delegation_run` — one inference request: resolved identities, request
  messages, effective sampling params, lifecycle
  `queued → running → succeeded | failed | cancelled`, timing, provider
  request id, finish reason, response preview, token usage and
  `billing_recorded`, plus `error_code` and the authorization snapshot.
* `delegation_audit_log` — append-only events for connection/assistant
  management, approvals/revocations, run creation/cancel/terminal and denied
  attempts.

Tables are created automatically with `Base.metadata.create_all` against the
Open WebUI engine at startup (no new dependency; the subsystem can also run
against a standalone SQLite URL via `DELEGATION_DATABASE_URL`).

## HTTP API

All endpoints require an authenticated Open WebUI principal (JWT or `sk-` API
key through `get_current_user`). The verification harness overrides the
principal dependency with test identities.

### Administrator (role `admin`)

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/v1/delegation/connections` | Register a funded connection (key sealed at rest) |
| `GET` | `/api/v1/delegation/connections` | List connections with masked keys |
| `GET` | `/api/v1/delegation/connections/{id}` | Connection detail (masked) |
| `PATCH` | `/api/v1/delegation/connections/{id}` | Update base/key/allow-list/status |
| `POST` | `/api/v1/delegation/assistants/{id}/approval` | `{action: approve|revoke|reject, reason?}` |
| `GET` | `/api/v1/delegation/admin/usage` | Token/run aggregates by connection, assistant, runner |
| `GET` | `/api/v1/delegation/admin/audit` | Audit log (optional `target_id`, `limit`) |

### Creators (any authenticated user)

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/v1/delegation/connections/catalog` | Non-secret active connections + allowed models |
| `POST` | `/api/v1/delegation/assistants` | Publish an assistant (`pending`); pin validated immediately |
| `GET` | `/api/v1/delegation/assistants?scope=published|mine|all` | Published (default) / own drafts / all (admin) |
| `GET` | `/api/v1/delegation/assistants/{id}` | Approved for everyone; drafts only for creator/admin |
| `PATCH` | `/api/v1/delegation/assistants/{id}` | Creator-or-admin edit; approved edits re-enter `pending` |
| `DELETE` | `/api/v1/delegation/assistants/{id}` | Creator-or-admin delete |

### Runners

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/v1/delegation/assistants/{id}/runs` | Admit a run (`202`); body is `{messages, temperature?, max_tokens?}` and **forbids** `model`, `base_url`, `api_key`, `connection_id` and any other extra field |
| `GET` | `/api/v1/delegation/runs` | Own runs; creators also see runs of their assistants; admins see all |
| `GET` | `/api/v1/delegation/runs/{id}` | Run status/result/usage (owner, assistant creator, or admin) |
| `POST` | `/api/v1/delegation/runs/{id}/cancel` | Owner/admin cancel; aborts the provider call |

Errors use a stable `{detail, code}` body, e.g. `ASSISTANT_PENDING_APPROVAL`
(409), `ASSISTANT_REVOKED` (409), `CREATOR_FORBIDDEN` (403),
`ADMIN_REQUIRED` (403), `MODEL_NOT_ALLOWED_ON_CONNECTION` (403),
`CONNECTION_DISABLED` (409), `RUN_NOT_FOUND` (404), `RUN_TERMINAL` (409),
`PROVIDER_ERROR`/`PROVIDER_TIMEOUT` (502/504).

## Revocation and in-flight requests

1. Revoking commits `approval_status=revoked` and records the audit event
   before the API responds. Every subsequent run admission re-reads the row
   and is rejected immediately with `ASSISTANT_REVOKED`.
2. Runs already `queued`/`running` are flagged `cancel_requested` with
   `cancel_reason=assistant_revoked`. The in-process executor tasks are
   cancelled (cancelling the `httpx` call, which closes the upstream
   connection); a DB-flag watcher (polled every 250 ms) provides the same
   abort path across multiple API workers.
3. Each run always reaches one terminal state. Cancellation finalizes
   `cancelled` with `error_code=ASSISTANT_REVOKED` (or `RUN_CANCELLED` for a
   user cancel). A provider response that already returned before cancellation
   settles `succeeded` with its actual usage (the quota was really consumed).

## How the requirement is verified

`scripts/verify_delegation.py` is a self-contained end-to-end scenario with
**two assistants, two users and two real HTTP fake providers** (distinct
funded keys/models/ports). It drives the FastAPI router over ASGI and the
fake providers over real sockets, then asserts 83 checks including:

* the 2×2 run matrix (Alice/Bob each run both assistants) and the provider-side
  identity record (`Authorization: Bearer <funding key>`, pinned model, path)
  matched to each run and to the billing aggregates;
* secret confinement (no key in any runner-facing response; whole-traffic
  scan; direct calls to the fake provider without/with a wrong key → 401);
* override attempts (`model`/`base_url`/`api_key`/`connection_id`/system
  message) → 422;
* copy-the-config into a new unapproved assistant → run rejected;
* creator/runner/admin/cross-user visibility and management separation;
* revocation → immediate `ASSISTANT_REVOKED` for both runners, the other
  assistant unaffected, the in-flight run terminates `cancelled` and the fake
  provider records the abort; user-initiated cancel and re-approval recovery;
* audit events and usage-report consistency.

Run it with an environment containing the backend dependencies
(fastapi, sqlalchemy, pydantic, httpx, cryptography, uvicorn), e.g. the
project virtualenv:

```bash
WEBUI_SECRET_KEY=<stable-random-secret> \
  python scripts/verify_delegation.py
# exit 0 + artifacts/delegation-verification-report.md / .json
```

The same scenario is exposed as a pytest test:

```bash
python -m pytest backend/tests/test_delegation.py -v
```

A latest run reports `83 passed, 0 failed`; the generated report contains the
identity/billing matrix and per-check details.

## Configuration

* `DELEGATION_SECRET_KEY` (preferred) or `WEBUI_SECRET_KEY` derives the
  AES-256-GCM key used to seal connection credentials (SHA-256 KDF). Use a
  stable value across restarts/replicas or stored keys become undecryptable.
* `DELEGATION_DATABASE_URL` / `DELEGATION_DATA_DIR` override the standalone
  database location; when embedded in Open WebUI the main engine is reused.
* The provider client speaks the OpenAI Chat Completions protocol
  (`POST {base_url}/chat/completions`, non-streaming); the fake provider
  implements the same contract for tests.

## Scope notes

This change delivers the server-side delegation boundary, persistence,
authorization, billing records, revocation/cancellation semantics and the
verification harness. A dedicated Svelte administration/runner UI can be
built on the documented API; the existing Open WebUI chat path is not
rewired to this delegation router because the feature is intentionally a
separate, auditable delegation surface.
