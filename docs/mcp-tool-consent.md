# MCP Read-Only Tool Consent (per App + Connection)

A trusted MCP App that reads the calendar repeatedly in one session used to
pop a confirmation dialog on **every** tool call, so completing a multi-step
read task required dozens of clicks. This feature adds **revocable,
scoped read-only authorization** so the user can say "always allow these
read-only tools for this App and this Connection" once; subsequent matching
calls run without a prompt, while writes, scope drift, unknown tools and
risky parameters still ask.

## Authorization boundary

Every grant is scoped to exactly one triple:

```
(user_id, app_id, connection_id)
```

There is **no inheritance** across users, apps or connections:

- Alice's grant for `(alice, calendar, conn-work)` never authorizes Bob.
- It never authorizes the same App's second connection `conn-personal`.
- It never authorizes a different App.

The engine lives in `backend/open_webui/utils/mcp_consent.py` and is
stdlib-only (no FastAPI/SQLAlchemy imports), so the decision logic is fully
unit-tested and exercisable by the simulation harness without the full
backend runtime.

## Decision at call time

`evaluate_consent()` runs, for every MCP call on the gated path:

1. **Session ownership** — the caller must own the session
   (`session_owner_id == user_id`). Mismatch → `session_mismatch` → confirm.
2. **Current tool exists** in the live MCP inventory → otherwise
   `unknown_tool` → confirm.
3. **Current tool classifies as read-only** — MCP `annotations.readOnlyHint`
   is authoritative (`destructiveHint`/`readOnlyHint: false` → write);
   without annotations a conservative verb heuristic is used and an
   ambiguous name resolves to `unknown` (never auto-allowed). An
   annotation/name conflict is flagged `classification_conflict`.
   Write tools → `write_tool` → confirm.
4. **Exact grant + snapshot match** — the active grant for the exact scope
   snapshots the read-only tools at grant time with a fingerprint of each
   tool's name + JSON schema + annotations. A missing tool
   (newly advertised) or a changed fingerprint (schema/annotation drift) →
   `scope_changed` → confirm. A revoked/superseded grant →
   `grant_revoked`; no grant at all → `not_authorized`.
5. **Parameter risk** — deterministic checks on the *arguments*:
   undeclared parameters, missing required parameters, sensitive parameter
   names (`token`, `api_key`, `password`, `secret`, …) with non-empty
   values, and mutation intent embedded in an `action`/`mode`/`method`
   value. Any signal → `parameter_risk` → confirm. Argument **values are
   never stored or logged**.

Only an `allow` decision skips the confirmation. The consent gate never
blocks a call the user explicitly approved through the normal approval
flow; it only suppresses prompts for grant-covered reads. If the consent
subsystem itself errors, the middleware falls back to the existing
`requires_tool_approval` gate (fail-safe toward asking).

## Revocation and immediacy

Grants are checked **live on every call** — there is no cached
"allowed" state. Revoking a grant (API, settings, or replacing it with a
refreshed snapshot) marks the row `revoked`/`superseded`; the very next
call evaluates to `grant_revoked` and prompts again. Rejecting a
confirmation creates no grant, so the next identical call prompts again.

## Audit events

`mcp_tool_consent_audit` (table + Alembic migration
`b7c2d4e5f6a7_add_mcp_consent_tables`) records one event per decision and
grant lifecycle action:

| event type | meaning |
| --- | --- |
| `mcp_consent.granted` | read-only snapshot grant created/refreshed |
| `mcp_consent.revoked` | grant revoked/superseded |
| `mcp_consent.call_allowed` | a call auto-allowed by a matching grant |
| `mcp_consent.confirmation_required` | the call still needs a dialog |
| `mcp_consent.call_approved` / `call_denied` | user resolution of a prompt |

Each event carries `user_id`, `app_id`, `connection_id`, optional
`session_id`/`tool_name`/`grant_id`, `decision`, stable `reason`, risk
*codes* and tool names. There is intentionally **no arguments/parameters
column**; the acceptance harness asserts that a planted secret parameter
value never appears in the audit stream.

## HTTP API (`/api/v1/mcp/consents`)

All endpoints authenticate the user and scope data to their own `user_id`.

- `GET /` — list the user's active grants (optional `app_id`,
  `connection_id` filters).
- `POST /` — create/refresh a read-only grant. Body:
  `{ "server_id": "<info.id of the MCP connection>", "app_id"?: ...,
  "connection_id"?: ... }`. The server connects to the MCP App and builds
  the tool snapshot from the **live** inventory; client-supplied tool
  lists are never trusted.
- `DELETE /{grant_id}` — revoke one of the user's grants (ownership checked).
- `POST /revoke` — revoke by `{grant_id}` or `{app_id, connection_id}`.
- `GET /audit?limit=100` — the user's redacted consent audit events.

The chat tool-call resolve endpoint
(`POST /api/v1/chats/{id}/messages/{message_id}/resolve`) also accepts
`remember_readonly_grant: true` on an `approve` action for an MCP call; the
backend snapshots the live connection and creates the scoped grant before
the approval resume runs. The TypeScript client is at
`src/lib/apis/mcpConsents/index.ts`; `resolveChatMessageToolCall` accepts
the same flag.

### App vs Connection identity in Open WebUI

An MCP server registration in `tool_server.connections` is itself a
connection whose stable id is `info.id` (the UI's "Connection ID", used in
`server:mcp:<id>` tool ids and MCP-app bindings). The service maps the
configuration to the engine boundary as follows
(`mcp_connection_identity()`):

- `app_id` = `info.app_id` if configured, else the registered `server_id`
  (the MCP App/application identity).
- `connection_id` = explicit `connection.connection_id` /
  `info.connection_id` / `connection.id` if present, else a stable opaque id
  derived from the endpoint URL (or the Tether target). Changing the
  endpoint changes the boundary (re-confirmation); rotating credentials
  does not.

The acceptance simulation uses explicit distinct app/connection ids to
prove the two-dimension isolation.

## Call-path integration

- `utils/tools.py::connect_mcp_server` now returns
  `(client, tool_specs, connection)`; the chat middleware stamps each MCP
  tool dict with `tool['mcp'] = {server_id, app_id, connection_id,
  tool_name}` and persists `mcp_target` on the saved function-call item.
- `utils/middleware.py`:
  - Before the `ask`-mode batch pause, every staged MCP call is peeked
    against the consent store; if **all** calls are grant-covered reads the
    batch executes inline without pausing; otherwise the existing
    confirmation UI flow is used (consent-covered siblings still resume
    automatically).
  - `execute_tool_call` runs the full audited consent check first; an
    allowed decision bypasses the legacy approval gate.
  - `resume_tool_calls` selects pending MCP calls whose live consent
    decision allows them (and keeps looping while such calls remain), so a
    grant created from the first dialog covers the rest of the batch in the
    same resume. Execution always re-evaluates live.
- `models/mcp_consents.py` provides the async SQLAlchemy store used by the
  service and router; the in-memory `ConsentStore` in the engine is the
  reference implementation used by tests and the simulation.

## Acceptance verification

The required acceptance is a deterministic simulation with a mock MCP tool
catalog, two users and a mixed read/write flow:

```bash
python3 backend/tests/acceptance_mcp_consent.py
# or:
python3 -m pytest backend/tests/ -q
```

It models the calendar App with two Connections (`conn-work`,
`conn-personal`), users `alice` and `bob`, and 20 scripted calls. The
headline count: **five consecutive schedule reads produce 1 confirmation
(the grant prompt) instead of 5**; the four repeated reads after the grant
are auto-allowed. Across the whole mixed flow there are exactly **13
confirmation dialogs**:

| reason | count |
| --- | --- |
| `not_authorized` (first read per scope: Alice work, Alice personal, Bob) | 3 |
| `write_tool` (create / 2× delete Alice, delete Bob) | 4 |
| `parameter_risk` (read with sensitive/undeclared param) | 1 |
| `unknown_tool` (tool absent from inventory) | 1 |
| `session_mismatch` (Alice caller on Bob-owned session) | 1 |
| `grant_revoked` (next call after revocation) | 1 |
| `scope_changed` (new tool + schema drift after inventory v2) | 2 |

Per user: Alice 10 prompts, Bob 3. The harness also asserts execution
accounting (rejected calls never reach the mock server; approved writes
do), cross-user/cross-connection non-inheritance, immediate revocation,
grant refresh after scope drift, and audit redaction (the planted secret
`sk-live-SENSITIVE-…` never appears in any audit event). Reports are
written to `artifacts/mcp_consent_acceptance_report.{txt,json}`.

A SQLite-backed integration smoke test of the real SQLAlchemy model +
async service (`/tmp/mcp_consent_db_smoke.py` in the development
environment) additionally verifies persistence, snapshot contents, the
service peek/audit hook and ownership-checked revocation.
