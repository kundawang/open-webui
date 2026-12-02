"""Bounded, machine-readable truncation for tool and retrieval results.

Large tool/MCP/retrieval results are length-limited before they reach the
model. Slicing a serialized JSON document at an arbitrary character offset
leaves an unparseable fragment: the reader cannot tell which entries survived
or how much data is missing. The helpers in this module keep the two output
classes separate:

* Structured results (a payload that parses as JSON) are truncated at entry
  boundaries. Every retained entry is preserved whole, including its source
  identifiers, and the output is always valid JSON carrying explicit
  ``truncation`` metadata (total entries, returned entries, dropped count and
  the character limit). When the complete payload was persisted elsewhere the
  caller passes its retrievable reference so the envelope points at it.
* Plain-text results keep the historical head-slice behaviour, with the
  truncation note stating the original and limit sizes explicitly.

The module deliberately imports only the standard library so it can be unit
tested without the application's runtime dependencies.
"""

from __future__ import annotations

import json
from typing import Any

# Headroom (characters) reserved for the envelope and its ``truncation`` block
# when measuring the serialized payload against the limit.
_ENVELOPE_RESERVE_CHARS = 256

# Longest string value kept verbatim inside a retained entry. Longer strings are
# shortened to JSON-valid prefixes so a single field cannot consume the whole
# budget. The marker is appended after slicing, so the effective ceiling is
# this value plus the marker length.
_MAX_STRING_CHARS = 4096
_STRING_TRUNCATION_MARKER = '…[truncated]'

# Keys of the bounded envelope. The marker is a reserved, underscore-prefixed
# name a normal tool result is unlikely to carry; it lets consumers distinguish
# an envelope from a tool that natively returns {'results': ..., 'truncation': ...}.
ENVELOPE_MARKER_KEY = '_bounded_tool_result'
ENVELOPE_RESULTS_KEY = 'results'
ENVELOPE_TRUNCATION_KEY = 'truncation'


class TruncationNoteBuilder:
    """Builds the human-readable note appended to truncated results.

    Extracted as a small class so callers (and tests) can reuse the exact
    wording, including the optional reference to the persisted full result.
    """

    @staticmethod
    def build(original_length: int, max_chars: int, full_result_ref: str | None = None) -> str:
        note = f'Truncated: {original_length} characters, limit {max_chars}'
        if full_result_ref:
            note += f', full result saved to {full_result_ref}'
        return note


def _shorten_string(value: str) -> str:
    """Shorten an over-long string to a JSON-valid prefix with an explicit marker."""
    if len(value) <= _MAX_STRING_CHARS:
        return value
    return value[:_MAX_STRING_CHARS] + _STRING_TRUNCATION_MARKER


def _bound_strings(value: Any) -> tuple[Any, int]:
    """Recursively cap string field lengths while keeping the value JSON-valid.

    Returns the bounded value together with the number of strings shortened.
    """
    if isinstance(value, str):
        if len(value) <= _MAX_STRING_CHARS:
            return value, 0
        return value[:_MAX_STRING_CHARS] + _STRING_TRUNCATION_MARKER, 1
    if isinstance(value, list):
        bounded = [_bound_strings(item) for item in value]
        return [item for item, _ in bounded], sum(count for _, count in bounded)
    if isinstance(value, dict):
        bounded = {key: _bound_strings(item) for key, item in value.items()}
        return {key: item for key, (item, _) in bounded.items()}, sum(
            count for _, count in bounded.values()
        )
    return value, 0


def _dump(value: Any) -> str:
    return json.dumps(value, separators=(',', ':'), ensure_ascii=False)


def _make_truncation(total_entries: int, returned_entries: int, max_chars: int, shortened_strings: int) -> dict:
    return {
        # True when entries were dropped or when a retained field was shortened.
        'truncated': returned_entries < total_entries or shortened_strings > 0,
        'total_entries': total_entries,
        'returned_entries': returned_entries,
        'omitted_entries': total_entries - returned_entries,
        'truncated_strings': shortened_strings,
        'limit_chars': max_chars,
    }


def _envelope(payload: Any, truncation: dict, full_result_ref: str | None) -> dict:
    if full_result_ref:
        truncation = {**truncation, 'full_result_ref': full_result_ref}
    return {
        ENVELOPE_MARKER_KEY: True,
        'results': payload,
        'truncation': truncation,
    }


def _fit_entries(entries: list, max_chars: int, full_result_ref: str | None) -> tuple[list, dict, str]:
    """Greedy entry retention followed by pop-to-fit.

    The greedy budget pass handles the common case in linear time. The final
    serialize-and-pop loop is the correctness guarantee: regardless of budget
    estimate error, the returned document is valid JSON and is the largest
    prefix of whole entries that serializes within ``max_chars`` (apart from
    the fixed envelope overhead, which no representation could shrink).
    """
    total_entries = len(entries)
    bounded = [_bound_strings(entry) for entry in entries]

    retained: list = []
    used = _ENVELOPE_RESERVE_CHARS
    for entry, _shortened in bounded:
        entry_size = len(_dump(entry)) + 1  # +1 for the separating comma
        if retained and used + entry_size > max_chars:
            break
        retained.append(entry)
        used += entry_size

    shortened_strings = sum(count for _, count in bounded[: len(retained)])
    while True:
        truncation = _make_truncation(total_entries, len(retained), max_chars, shortened_strings)
        serialized = _dump(_envelope(retained, truncation, full_result_ref))
        if len(serialized) <= max_chars or not retained:
            return retained, truncation, serialized
        retained.pop()
        shortened_strings = sum(count for _, count in bounded[: len(retained)])


def _fit_mapping(payload: dict, max_chars: int, full_result_ref: str | None) -> tuple[dict, dict, str]:
    """Mapping counterpart of :func:`_fit_entries`: whole key/value pairs are kept."""
    total_entries = len(payload)
    bounded_items = [(key, *_bound_strings(value)) for key, value in payload.items()]

    retained_items: list = []
    used = _ENVELOPE_RESERVE_CHARS
    for key, value, _shortened in bounded_items:
        entry_size = len(_dump(str(key))) + len(_dump(value)) + 3  # "key":value,
        if retained_items and used + entry_size > max_chars:
            break
        retained_items.append((key, value))
        used += entry_size

    shortened_strings = sum(count for _, _, count in bounded_items[: len(retained_items)])
    while True:
        retained = dict((key, value) for key, value in retained_items)
        truncation = _make_truncation(total_entries, len(retained_items), max_chars, shortened_strings)
        serialized = _dump(_envelope(retained, truncation, full_result_ref))
        if len(serialized) <= max_chars or not retained_items:
            return retained, truncation, serialized
        retained_items.pop()
        shortened_strings = sum(count for _, _, count in bounded_items[: len(retained_items)])


def bounded_structured_result(
    content: str,
    max_chars: int,
    full_result_ref: str | None = None,
) -> str:
    """Return a valid-JSON bounded representation of an over-long JSON string.

    ``content`` must parse as JSON; callers that cannot parse their payload
    should use :func:`bounded_text_result` instead. Top-level arrays and
    objects are truncated at entry boundaries so every retained item is intact
    and source identifiers are never sliced mid-field. Scalar JSON payloads
    (numbers, booleans, null) cannot be truncated structurally and fall back to
    text-style truncation; a JSON string whose shortened form fits is returned
    as an intact JSON string.

    The output always parses as JSON and carries a ``truncation`` object with
    ``truncated``, ``total_entries``, ``returned_entries``, ``omitted_entries``,
    ``truncated_strings`` and ``limit_chars``. ``truncated`` is also true when
    a retained entry had one of its string fields shortened even if no entry
    was dropped. When ``full_result_ref`` is provided it is included as
    ``full_result_ref`` so the complete payload remains retrievable.
    """
    payload = json.loads(content)

    if isinstance(payload, list):
        _, _, serialized = _fit_entries(payload, max_chars, full_result_ref)
        return serialized

    if isinstance(payload, dict):
        _, _, serialized = _fit_mapping(payload, max_chars, full_result_ref)
        return serialized

    if isinstance(payload, str):
        shortened = _shorten_string(payload)
        serialized = _dump(shortened)
        if len(serialized) <= max_chars:
            return serialized

    return bounded_text_result(content, max_chars, full_result_ref)


def bounded_text_result(
    content: str,
    max_chars: int,
    full_result_ref: str | None = None,
) -> str:
    """Truncate plain text using the historical head slice and an explicit note.

    The note always states the original size and the limit, so the reader can
    distinguish a truncated result from a complete one even when the full
    payload could not be persisted (``full_result_ref`` is ``None``).
    """
    note = TruncationNoteBuilder.build(len(content), max_chars, full_result_ref)
    return f'{content[:max_chars]}\n\n[{note}]'


def bound_tool_result(content: str, max_chars: int, full_result_ref: str | None = None) -> str:
    """Apply the appropriate bounded representation to a serialized tool result.

    JSON-parseable content gets the structured, entry-preserving envelope;
    everything else keeps the plain-text head slice with its explicit note.
    Content already within ``max_chars`` is returned untouched.
    """
    if not max_chars or not content or len(content) <= max_chars:
        return content

    try:
        json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return bounded_text_result(content, max_chars, full_result_ref)

    return bounded_structured_result(content, max_chars, full_result_ref)


def unwrap_bounded_envelope(parsed: Any) -> Any:
    """Return the original-shape payload of a bounded envelope, else ``parsed``.

    Downstream consumers (e.g. citation extraction) historically expect the
    tool's native shape (a list for retrieval results). An envelope replaces it
    with a marked ``{'_bounded_tool_result': true, 'results': <payload>,
    'truncation': {...}}`` document; this helper restores the payload while
    leaving every other value untouched, so historical messages and
    non-truncated results behave exactly as before.
    """
    if (
        isinstance(parsed, dict)
        and parsed.get(ENVELOPE_MARKER_KEY) is True
        and ENVELOPE_RESULTS_KEY in parsed
        and ENVELOPE_TRUNCATION_KEY in parsed
    ):
        return parsed[ENVELOPE_RESULTS_KEY]
    return parsed
