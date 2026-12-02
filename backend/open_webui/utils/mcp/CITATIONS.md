# MCP tool-result citations

Open WebUI can render citation sources that an MCP server attaches directly to a
`tools/call` result — no callback API or extra credentials are required. The
server declares sources on the protocol-level `_meta` envelope; Open WebUI
validates them in the execution context of the call and turns the accepted
entries into the numbered citations shown under the assistant message.

## Envelope format

Add an `openwebui:citations` array to the result's `_meta` object. Each entry is
one citable web source with a URL, a title and a short snippet:

```json
{
  "content": [{ "type": "text", "text": "The warranty covers parts for two years." }],
  "_meta": {
    "openwebui:citations": [
      {
        "url": "https://docs.example.com/warranty",
        "title": "Warranty terms",
        "snippet": "The warranty covers parts for two years."
      },
      {
        "url": "https://docs.example.com/returns",
        "title": "Returns policy",
        "snippet": "Returns accepted within 30 days."
      }
    ]
  }
}
```

| Field   | Required | Notes                                                                 |
| ------- | -------- | --------------------------------------------------------------------- |
| `url`   | yes      | Absolute `http://` or `https://` URL with a hostname.                |
| `title` | no       | Plain text, capped at 300 characters; falls back to the URL.         |
| `snippet` | no     | Plain text excerpt, capped at 2000 characters.                       |

At most 10 entries are read; duplicate URLs are collapsed to the first
declaration.

## Validation and security rules

The envelope is untrusted input. Every entry is checked before it becomes a
citation, and invalid entries are dropped individually without failing the
tool call:

- Only `http`/`https` URLs with a real hostname are accepted. `javascript:`,
  `data:`, `file:`, `vbscript:`, scheme-relative URLs, URLs without a host, and
  URLs containing userinfo (`https://user:pass@host/...`) are rejected.
- Titles and snippets are treated as plain text. They are HTML-escaped when
  emitted into model-facing `<source>` tags, and the citation UI renders text
  content only — a tool cannot inject scripts through a citation.
- The owning MCP connection is stamped by Open WebUI when the source is built,
  not taken from the payload. A tool on one connection cannot forge a citation
  that appears to originate from another connection, and the unguessable token
  carrying the sources is scoped to the call's execution context.
- Sources are filtered through the same user and connection access checks that
  govern the tool call itself: a connection the caller cannot use never runs, so
  it can never produce citations.
- A result without a well-formed `openwebui:citations` envelope behaves exactly
  as before — no sources are created and the tool text is unchanged.

## How citations are numbered

Accepted sources join the chat's shared citation numbering in call order. A URL
keeps its number across turns, and new URLs take the next number, so a model
streaming its answer in chunks can reference `[1]`, `[2]`, `[3]` and every
marker resolves to a saved, openable link.
