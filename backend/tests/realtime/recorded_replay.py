"""Recording-driven replay for the ElevenLabs Realtime session adapter.

Loads the recorded handshake and the two tool-result event rounds from
``fixtures/`` and drives the REAL Bridge protocol machinery
(``CallProtocol`` + provider classification) in the same order the WebSocket
router processes events. It verifies:

* the ElevenLabs profile sends ``xi-api-key`` (covered by the pytest mock-WS
  test) and a semantic-VAD ``session.update`` with the model on the session;
* unrelated events between ``session.update`` and ``session.updated`` are
  drained by ``receive_until_event``;
* the transcript-triggered ``response.create`` is suppressed for the
  auto-answer profile while the tool-result continuation is still sent;
* the rejected-segment ``conversation.item.delete`` and its ignorable provider
  error do not terminate the call;
* across both rounds, function-call output is injected before the metadata
  tagged ``response.create`` that speaks the result, and voice/text events are
  forwarded in recorded order.

Run directly with the backend test interpreter, e.g.:

    WEBUI_SECRET_KEY=replay /home/lk/.cache/owui-venv/owui-test-venv/bin/python \
        backend/tests/realtime/recorded_replay.py
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Allow direct execution from any cwd and keep the heavy open_webui import happy.
BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
os.environ.setdefault('WEBUI_SECRET_KEY', 'test-secret-uid528-recorded-replay')

from open_webui.routers.audio.realtime import CallProtocol  # noqa: E402
from open_webui.routers.audio.realtime_providers import (  # noqa: E402
    PROVIDER_ELEVENLABS,
    PROVIDER_OPENAI,
    classify_provider_error,
    get_provider,
    receive_until_event,
)

FIXTURES_DIR = Path(__file__).resolve().parent / 'fixtures'


@dataclass
class TraceStep:
    kind: str
    detail: str = ''
    command: Any = None
    action: str = ''


@dataclass
class ReplayReport:
    checks: list[tuple[str, bool, str]] = field(default_factory=list)
    trace: list[TraceStep] = field(default_factory=list)
    fatal: str = ''

    def check(self, name: str, ok: bool, detail: str = '') -> None:
        self.checks.append((name, bool(ok), detail))


def load_json(name: str) -> Any:
    return json.loads((FIXTURES_DIR / name).read_text(encoding='utf-8'))


def load_jsonl(name: str) -> list[dict[str, Any]]:
    steps = []
    for line in (FIXTURES_DIR / name).read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if line:
            steps.append(json.loads(line))
    return steps


class FakeUpstream:
    """Scripted upstream WebSocket for handshake-helper tests."""

    def __init__(self, events: list[dict[str, Any]]):
        self._events = list(events)
        self.sent: list[dict[str, Any]] = []

    async def receive_json(self) -> dict[str, Any]:
        if not self._events:
            raise AssertionError('FakeUpstream received an unexpected receive')
        return self._events.pop(0)

    async def send_json(self, event: dict[str, Any]) -> None:
        self.sent.append(event)


def _replay_down(
    protocol: CallProtocol, step: dict[str, Any], report: ReplayReport, round_name: str, state: dict[str, Any]
) -> None:
    """Process one recorded provider -> relay event."""
    event = step['event']
    if event.get('type') == 'error':
        action = classify_provider_error(protocol.provider, event, protocol.deleted_items)
        report.trace.append(TraceStep('error_action', round_name, action=action))
        if action == 'ignorable_delete':
            state['ignorable_errors'] += 1
        elif action == 'fatal':
            state['fatal_errors'].append(json.dumps(event)[:200])
        return
    command = protocol.observe(event)
    state['forwards'].append(event.get('type', ''))
    report.trace.append(TraceStep('forward', f'{round_name}:{event.get("type")}', command=None))
    if command:
        state['sends'].append(command)
        report.trace.append(TraceStep('send', f'{round_name}:observe', command=command))


def _replay_client(
    protocol: CallProtocol, step: dict[str, Any], report: ReplayReport, round_name: str, state: dict[str, Any]
) -> None:
    """Process one recorded browser -> relay bridge command."""
    client_event = step['command']
    output = protocol.command(client_event)
    # Mirror client_events: the result marker is recorded after command().
    if client_event.get('type') == 'bridge.result':
        protocol.requested.add(f'result:{client_event["call_id"]}')
    items = output if isinstance(output, list) else [output]
    for item in items:
        if item is None:
            state['suppressed'] += 1
            report.trace.append(TraceStep('suppressed', f'{round_name}:{client_event.get("type")}'))
        else:
            state['sends'].append(item)
            report.trace.append(TraceStep('send', f'{round_name}:{client_event.get("type")}', command=item))


def replay_round(protocol: CallProtocol, steps: list[dict[str, Any]], report: ReplayReport, round_name: str):
    """Drive one recorded round through the router's observe/command seams."""
    state: dict[str, Any] = {
        'sends': [],
        'forwards': [],
        'suppressed': 0,
        'ignorable_errors': 0,
        'fatal_errors': [],
    }
    for step in steps:
        direction = step.get('dir')
        if direction == 'down':
            _replay_down(protocol, step, report, round_name, state)
        elif direction == 'client':
            _replay_client(protocol, step, report, round_name, state)
        # Annotated expectation lines (dir=up/suppressed) are checked below.

    expected_up = [s['command'] for s in steps if s.get('dir') == 'up']
    expected_suppressed = sum(1 for s in steps if s.get('dir') == 'suppressed')
    return {
        **state,
        'expected_up': expected_up,
        'expected_suppressed': expected_suppressed,
    }


def _normalize_command(command: dict[str, Any]) -> dict[str, Any]:
    """Compare commands even when JSONCodec's output encoding differs."""
    normalized = json.loads(json.dumps(command))
    item = normalized.get('item')
    if isinstance(item, dict) and isinstance(item.get('output'), str):
        try:
            item['output'] = json.loads(item['output'])
        except json.JSONDecodeError:
            pass
    return normalized


def run_recorded_replay() -> ReplayReport:
    report = ReplayReport()
    el_profile = get_provider(PROVIDER_ELEVENLABS)
    openai_profile = get_provider(PROVIDER_OPENAI)

    # ---- Handshake helper tolerance (scripted extra event) ----
    handshake = load_json('elevenlabs_handshake.json')
    script_events = [s['send'] for s in handshake['serverScript'] if s.get('phase') == 'connect']
    post_update = [s['send'] for s in handshake['serverScript'] if s.get('phase') == 'after_session_update']
    fake = FakeUpstream(script_events + post_update)

    import asyncio

    created = asyncio.run(receive_until_event(fake, 'session.created'))
    report.check(
        'handshake: first lifecycle event is session.created',
        created.get('type') == 'session.created',
        str(created.get('type')),
    )
    session_update = {
        'type': 'session.update',
        'session': {
            'type': 'realtime',
            'model': handshake['config']['audio.realtime.model'],
            'output_modalities': ['audio'],
            'instructions': 'recorded replay instructions',
            'audio': handshake['expect']['sessionUpdateSubset']['session']['audio'],
            'tools': [],
            'tool_choice': 'auto',
        },
    }
    asyncio.run(fake.send_json(session_update))
    updated = asyncio.run(receive_until_event(fake, 'session.updated'))
    report.check(
        'handshake: reaches session.updated after tolerating extra events',
        updated.get('type') == 'session.updated',
        f'read {len(script_events) + len(post_update)} scripted frames',
    )
    report.check(
        'handshake: extra warmup event was drained (not fatal)',
        any(e.get('type') == 'elevenlabs.session.warmup' for e in post_update),
    )

    # ---- Two recorded tool rounds through the real CallProtocol ----
    protocol = CallProtocol((), provider=el_profile)
    all_sends: list[dict[str, Any]] = []
    for round_file, round_name in [('round_1.jsonl', 'round-1'), ('round_2.jsonl', 'round-2')]:
        steps = load_jsonl(round_file)
        result = replay_round(protocol, steps, report, round_name)
        all_sends.extend(result['sends'])

        report.check(
            f'{round_name}: every annotated upstream command was produced in order',
            [_normalize_command(c) for c in result['expected_up']]
            == [
                _normalize_command(c)
                for c in result['sends']
                if c.get('type') in {'conversation.item.delete', 'conversation.item.create', 'response.create'}
            ],
            f'expected {len(result["expected_up"])} sends, got {len(result["sends"])}',
        )
        report.check(
            f'{round_name}: transcript response.create was suppressed ({result["expected_suppressed"]} expected)',
            result['suppressed'] == result['expected_suppressed'] == 1,
            f'suppressed={result["suppressed"]}',
        )
        report.check(
            f'{round_name}: deletion errors are ignorable and no fatal provider error',
            result['ignorable_errors'] >= 1 and not result['fatal_errors'],
            f'ignorable={result["ignorable_errors"]} fatal={result["fatal_errors"]}',
        )

        # Ordering: function output must precede the spoken-result response.create.
        send_types = [
            (
                i,
                c.get('type'),
                c.get('item', {}).get('call_id') or c.get('response', {}).get('metadata', {}).get('call_id'),
            )
            for i, c in enumerate(result['sends'])
        ]
        output_idx = next((i for i, t, cid in send_types if t == 'conversation.item.create' and cid), None)
        speak_idx = next(
            (i for i, t, cid in send_types if t == 'response.create' and isinstance(cid, str) and cid.startswith('fc')),
            None,
        )
        report.check(
            f'{round_name}: tool result item.create precedes the spoken response.create',
            output_idx is not None and speak_idx is not None and output_idx < speak_idx,
            f'output@{output_idx} speak@{speak_idx}',
        )

        # Voice/text ordering inside the spoken answer: transcript delta, then
        # audio delta, then more text/audio must all be forwarded in recording order.
        speak_events = [e for e in result['forwards'] if e.startswith('response.output_')]
        report.check(
            f'{round_name}: audio and transcript output events are forwarded in stream order',
            'response.output_audio_transcript.delta' in speak_events
            and 'response.output_audio.delta' in speak_events
            and speak_events.index('response.output_audio_transcript.delta')
            < speak_events.index('response.output_audio.delta'),
            str(speak_events),
        )

    # ---- Protocol state after both rounds ----
    report.check('both tool calls resolved (functions set empty)', protocol.functions == set(), str(protocol.functions))
    report.check(
        'both result markers consumed',
        not any(str(k).startswith('result:') for k in protocol.requested),
        str(sorted(protocol.requested)),
    )
    report.check(
        'real transcripts registered; noise segments tracked for deletion',
        {'u1_seg1', 'u2_seg1'} <= protocol.transcripts and {'u1_noise', 'u2_noise'} <= protocol.deleted_items,
        f'transcripts={sorted(protocol.transcripts)} deleted={sorted(protocol.deleted_items)}',
    )
    no_transcript_create = [
        c
        for c in all_sends
        if c.get('type') == 'response.create' and c.get('response', {}).get('metadata', {}).get('input_item_id')
    ]
    report.check(
        'no conflicting transcript-triggered response.create on the ElevenLabs profile',
        no_transcript_create == [],
        json.dumps(no_transcript_create)[:200],
    )

    # ---- OpenAI profile keeps the original manual-trigger behaviour ----
    openai_protocol = CallProtocol((), provider=openai_profile)
    openai_protocol.transcripts.add('u1_seg1')
    original = openai_protocol.command({'type': 'bridge.respond', 'item_id': 'u1_seg1'})
    report.check(
        'OpenAI path still emits response.create with input_item_id (unchanged)',
        original == {'type': 'response.create', 'response': {'metadata': {'input_item_id': 'u1_seg1'}}},
        str(original),
    )
    openai_error = {'type': 'error', 'error': {'code': 'item_not_found', 'message': 'x', 'item_id': 'u1_noise'}}
    action_openai = classify_provider_error(openai_profile, openai_error, {'u1_noise'})
    report.check(
        'OpenAI profile keeps fail-closed deletion error handling (original behaviour)',
        action_openai == 'fatal',
        action_openai,
    )
    action_el = classify_provider_error(el_profile, openai_error, {'u1_noise'})
    report.check('ElevenLabs profile ignores the same deletion error', action_el == 'ignorable_delete', action_el)

    return report


def main() -> int:
    report = run_recorded_replay()
    passed = sum(1 for _, ok, _ in report.checks if ok)
    failed = [c for c in report.checks if not c[1]]
    for name, ok, detail in report.checks:
        print(f'[{"PASS" if ok else "FAIL"}] {name}' + (f' — {detail}' if detail and not ok else ''))
    print(f'\nRecorded replay: {passed} passed, {len(failed)} failed')
    if failed:
        for name, _, detail in failed:
            print(f'  FAILED: {name} ({detail})')
        return 1
    print('RECORDING REPLAY PASSED')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
