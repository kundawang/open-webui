"""Tests for bounded, valid-JSON truncation of structured tool results.

Covers parseability, the character ceiling, entry/source-identifier
preservation, truncation accounting, full-result reference consistency and the
plain-text fallback. The module under test is stdlib-only on purpose, so these
tests run without the application's runtime dependencies.
"""

import json

import pytest

from open_webui.utils.tool_result_bounds import (
    TruncationNoteBuilder,
    bound_tool_result,
    bounded_structured_result,
    bounded_text_result,
    unwrap_bounded_envelope,
)


def make_sources(count):
    """Fixed multi-source result: every entry carries stable source identifiers."""
    return [
        {
            'id': f'source-{index:04d}',
            'source': f'https://example.test/docs/{index:04d}',
            'title': f'Document number {index}',
            'content': f'Body text {index} ' * 20,
            'metadata': {'doc_id': f'doc-{index:04d}', 'rank': index},
        }
        for index in range(count)
    ]


# ---------------------------------------------------------------- parseability

class TestStructuredEnvelope:
    def test_truncated_array_is_valid_json_with_explicit_metadata(self):
        content = json.dumps(make_sources(25), ensure_ascii=False)
        result = bounded_structured_result(content, max_chars=2000)

        parsed = json.loads(result)  # must parse; the old slice did not
        assert set(parsed.keys()) == {'_bounded_tool_result', 'results', 'truncation'}
        assert parsed['_bounded_tool_result'] is True

        truncation = parsed['truncation']
        assert truncation['truncated'] is True
        assert truncation['total_entries'] == 25
        assert truncation['returned_entries'] == len(parsed['results'])
        assert truncation['omitted_entries'] == 25 - len(parsed['results'])
        assert truncation['limit_chars'] == 2000
        assert truncation['returned_entries'] >= 1
        assert truncation['omitted_entries'] >= 1

    def test_retained_entries_are_complete_including_source_ids(self):
        sources = make_sources(10)
        content = json.dumps(sources, ensure_ascii=False)
        result = bounded_structured_result(content, max_chars=1500)

        retained = json.loads(result)['results']
        original_by_id = {item['id']: item for item in sources}
        for entry in retained:
            # Whole entry survived: every field and the source id is intact.
            assert entry == original_by_id[entry['id']]
            assert entry['source'].startswith('https://example.test/docs/')
            assert entry['metadata']['doc_id']

    def test_accounting_matches_the_retained_prefix(self):
        sources = make_sources(30)
        result = bounded_structured_result(json.dumps(sources), max_chars=3000)
        parsed = json.loads(result)

        retained_ids = [item['id'] for item in parsed['results']]
        expected_ids = [item['id'] for item in sources[: len(retained_ids)]]
        assert retained_ids == expected_ids  # prefix, no reordered/dropped-within entries
        t = parsed['truncation']
        assert t['returned_entries'] + t['omitted_entries'] == t['total_entries']

    def test_dict_payload_truncates_at_key_boundaries(self):
        payload = {f'key-{index:03d}': {'source': f'src-{index}', 'v': 'x' * 100} for index in range(40)}
        result = bounded_structured_result(json.dumps(payload), max_chars=1200)
        parsed = json.loads(result)

        assert isinstance(parsed['results'], dict)
        for key, value in parsed['results'].items():
            assert key in payload
            assert value == payload[key]  # whole key/value pair retained
        t = parsed['truncation']
        assert t['total_entries'] == 40
        assert t['returned_entries'] == len(parsed['results'])
        assert t['omitted_entries'] == 40 - len(parsed['results'])

    def test_full_result_ref_is_carried_through(self):
        content = json.dumps(make_sources(20))
        ref = '/home/user/.open-webui/users/u1/outputs/abc123.txt on the machine'
        result = bounded_structured_result(content, max_chars=2000, full_result_ref=ref)

        truncation = json.loads(result)['truncation']
        assert truncation['full_result_ref'] == ref

    def test_no_ref_means_ref_field_is_absent_not_blank(self):
        content = json.dumps(make_sources(20))
        result = bounded_structured_result(content, max_chars=2000)
        assert 'full_result_ref' not in json.loads(result)['truncation']


# ------------------------------------------------------------- length ceiling

class TestBounds:
    @pytest.mark.parametrize('max_chars', [500, 1000, 2000, 5000])
    def test_never_exceeds_the_limit_for_arrays(self, max_chars):
        content = json.dumps(make_sources(50), ensure_ascii=False)
        result = bounded_structured_result(content, max_chars=max_chars)
        assert len(result) <= max_chars
        json.loads(result)

    @pytest.mark.parametrize('max_chars', [500, 1000, 2000])
    def test_never_exceeds_the_limit_for_mappings(self, max_chars):
        payload = {f'k{i}': {'blob': 'z' * 300} for i in range(50)}
        result = bounded_structured_result(json.dumps(payload), max_chars=max_chars)
        assert len(result) <= max_chars
        json.loads(result)

    def test_single_huge_entry_still_yields_valid_bounded_json(self):
        # One entry bigger than the whole budget: envelope must stay valid and
        # bounded, reporting that no entry fully fit.
        content = json.dumps([{'id': 'big', 'blob': 'q' * 10000}])
        result = bounded_structured_result(content, max_chars=600)
        assert len(result) <= 600
        parsed = json.loads(result)
        assert parsed['truncation']['total_entries'] == 1
        assert parsed['truncation']['omitted_entries'] == 1
        assert parsed['results'] == []

    def test_boundary_exactly_at_limit_is_not_touched(self):
        content = json.dumps(make_sources(3), ensure_ascii=False)
        assert bound_tool_result(content, len(content)) == content
        assert bound_tool_result(content, len(content) + 1) == content

    def test_boundary_one_char_over_triggers_truncation(self):
        content = json.dumps(make_sources(8), ensure_ascii=False)
        result = bound_tool_result(content, max_chars=len(content) - 1)
        assert len(result) <= len(content) - 1
        parsed = json.loads(result)
        assert parsed['truncation']['truncated'] is True

    def test_long_string_field_is_capped_but_stays_valid_json(self):
        content = json.dumps([{'id': 's1', 'text': 'a' * 20000}])
        result = bounded_structured_result(content, max_chars=5000)
        parsed = json.loads(result)
        assert len(result) <= 5000
        # The single entry is retained, but its string field was shortened, so
        # truncation must still be reported rather than looking complete.
        assert parsed['truncation']['truncated'] is True
        assert parsed['truncation']['omitted_entries'] == 0
        assert parsed['truncation']['truncated_strings'] == 1
        assert parsed['results'][0]['id'] == 's1'
        assert parsed['results'][0]['text'].endswith('…[truncated]')

    def test_multiple_shortened_strings_are_counted(self):
        # Each field exceeds the per-field cap but the shortened entry fits the
        # overall limit, so the entry is retained with both fields shortened.
        content = json.dumps([{'id': 's1', 'a': 'm' * 5000, 'b': 'n' * 6000}])
        result = bounded_structured_result(content, max_chars=10000)
        parsed = json.loads(result)
        assert len(result) <= 10000
        assert parsed['truncation']['truncated_strings'] == 2
        assert parsed['truncation']['truncated'] is True
        assert parsed['truncation']['omitted_entries'] == 0


# --------------------------------------------------------------- empty results

class TestEmptyAndSmall:
    def test_empty_array(self):
        result = bounded_structured_result('[]', max_chars=100)
        parsed = json.loads(result)
        assert parsed['results'] == []
        assert parsed['truncation'] == {
            'truncated': False,
            'total_entries': 0,
            'returned_entries': 0,
            'omitted_entries': 0,
            'truncated_strings': 0,
            'limit_chars': 100,
        }

    def test_empty_object(self):
        result = bounded_structured_result('{}', max_chars=100)
        parsed = json.loads(result)
        assert parsed['results'] == {}
        assert parsed['truncation']['total_entries'] == 0
        assert parsed['truncation']['truncated'] is False

    def test_small_result_under_limit_is_returned_untouched(self):
        content = json.dumps(make_sources(2), ensure_ascii=False)
        assert bound_tool_result(content, max_chars=100000) == content

    def test_zero_or_none_limit_disables_truncation(self):
        content = json.dumps(make_sources(5))
        assert bound_tool_result(content, max_chars=0) == content
        assert bound_tool_result(content, max_chars=None) == content

    def test_empty_string_is_returned_untouched(self):
        assert bound_tool_result('', max_chars=10) == ''


# ------------------------------------------------------------- plain-text path

class TestPlainText:
    def test_text_keeps_head_slice_and_explicit_note_without_storage(self):
        content = 'x' * 5000
        result = bounded_text_result(content, max_chars=1000)
        assert result.startswith('x' * 1000)
        assert 'Truncated: 5000 characters, limit 1000' in result
        # No machine storage: status is still explicit, never presented as whole.
        assert 'full result saved to' not in result

    def test_text_note_includes_reference_when_saved(self):
        ref = '/outputs/abcd.txt on the machine'
        result = bounded_text_result('y' * 3000, max_chars=500, full_result_ref=ref)
        assert f'full result saved to {ref}' in result

    def test_unparseable_json_falls_back_to_text_note(self):
        content = '{' + json.dumps(make_sources(10))[1:]  # deliberately broken
        result = bound_tool_result(content, max_chars=800)
        assert result.startswith(content[:800])
        assert 'Truncated:' in result
        with pytest.raises(json.JSONDecodeError):
            json.loads(result)  # text path intentionally does not fake JSON

    def test_note_builder_wording(self):
        assert TruncationNoteBuilder.build(120, 50) == 'Truncated: 120 characters, limit 50'
        note = TruncationNoteBuilder.build(120, 50, 'p on the machine')
        assert note == 'Truncated: 120 characters, limit 50, full result saved to p on the machine'


# ----------------------------------------------------------- reference parity

class TestReferenceConsistency:
    def test_ref_in_envelope_matches_the_one_passed_in(self):
        ref = '/home/u/.open-webui/users/u/outputs/deadbeef.txt on the machine'
        result = bound_tool_result(json.dumps(make_sources(15)), max_chars=1800, full_result_ref=ref)
        assert json.loads(result)['truncation']['full_result_ref'] == ref

    def test_without_storage_truncation_status_is_still_explicit(self):
        # Mirrors process_tool_result when save_tool_result_to_machine returns None.
        result = bound_tool_result(json.dumps(make_sources(15)), max_chars=1800, full_result_ref=None)
        t = json.loads(result)['truncation']
        assert t['truncated'] is True
        assert t['omitted_entries'] > 0
        assert 'full_result_ref' not in t

    def test_scalar_json_string_fallback(self):
        content = json.dumps('word ' * 2000)
        result = bound_tool_result(content, max_chars=300)
        # Either an intact shortened JSON string or the explicit text note;
        # in both cases the output must not silently claim completeness.
        try:
            parsed = json.loads(result)
            assert isinstance(parsed, str)
        except json.JSONDecodeError:
            assert 'Truncated:' in result


# ------------------------------------------------------------- envelope unwrap

class TestEnvelopeUnwrap:
    def test_unwrap_restores_native_list_shape(self):
        sources = make_sources(20)
        envelope = json.loads(bound_tool_result(json.dumps(sources), max_chars=1800))
        restored = unwrap_bounded_envelope(envelope)
        assert isinstance(restored, list)
        assert restored == sources[: len(restored)]
        assert all(item['id'] == sources[index]['id'] for index, item in enumerate(restored))

    def test_unwrap_restores_native_dict_shape(self):
        payload = {f'k{i}': i for i in range(40)}
        envelope = json.loads(bound_tool_result(json.dumps(payload), max_chars=500))
        restored = unwrap_bounded_envelope(envelope)
        assert isinstance(restored, dict)
        assert all(payload[key] == value for key, value in restored.items())

    def test_unwrap_leaves_historical_shapes_untouched(self):
        # The pre-envelope list wrapper and ordinary tool dicts must pass through.
        assert unwrap_bounded_envelope({'results': make_sources(3)}) == {'results': make_sources(3)}
        assert unwrap_bounded_envelope({'error': 'boom'}) == {'error': 'boom'}
        assert unwrap_bounded_envelope(['a', 'b']) == ['a', 'b']
        assert unwrap_bounded_envelope('plain text') == 'plain text'
        assert unwrap_bounded_envelope(None) is None

    def test_unwrap_requires_the_marker_not_just_key_names(self):
        # A tool natively returning results/truncation keys must not be unwrapped.
        native = {'results': [1, 2], 'truncation': {'note': 'tool-owned'}}
        assert unwrap_bounded_envelope(native) == native

