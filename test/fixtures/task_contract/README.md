# Recorded task-output responses

Recordings used to verify the optional structured-output contract for **title**
and **follow-up question** generation (`backend/open_webui/utils/task_contract.py`,
`src/lib/utils/taskOutput.ts`).

## Layout

- `manifest.json` — one entry per recording with its task (`title` /
  `follow_ups`), response class (`compliant` / `malformed` / `unsupported`),
  HTTP status, the raw fixture file and the expected UI-usable result.
- `*.json` — raw recorded HTTP response bodies:
  - `200` files are OpenAI-compatible chat completions; the model output is at
    `choices[0].message.content`;
  - `*_provider_400.json` files are provider error bodies returned when a
    connection rejects `response_format` / `json_schema`.

## Coverage

| Class | Examples | Expected UI result |
| --- | --- | --- |
| Compliant | `title_compliant_json.json`, `followups_compliant_json.json`, `*_structured.json` | Exact title / suggestion list |
| Malformed | prose + fenced JSON, single-quoted JSON, wrong types, nested raw JSON block as title, 120-char title, mixed item types, 401-char items, duplicates, count overflow | Valid values salvaged; invalid values dropped; `null`/`[]` when nothing is usable; raw JSON is never a title |
| Unsupported | `*_provider_400.json` (schema rejected), `*_unsupported_plain_prose.json` / `followups_unsupported_prose_only.json` (no JSON envelope) | Rejection detected → one retry without `response_format` (`*_text_fallback_after_retry.json`); prose-only answers yield safe empty results and the caller applies its title fallback |

## Running the checks

```bash
# Backend contract + router retry orchestration (pytest)
python3 -m pytest backend/tests/ -q

# Frontend parser (vitest, from the repository root after npm install)
npx vitest run src/lib/utils/taskOutput.test.ts
```

The same manifest drives both suites
(`backend/tests/test_task_output_contract.py`,
`backend/tests/test_task_contract_router.py`,
`src/lib/utils/taskOutput.test.ts`), so the Python and TypeScript parsers are
checked against identical recordings.
