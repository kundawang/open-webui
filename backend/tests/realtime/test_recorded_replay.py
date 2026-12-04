"""Pytest wrapper around the recording-driven replay of the two tool rounds."""

import sys
from pathlib import Path

# Allow `import recorded_replay` under any pytest import mode / rootdir.
TEST_DIR = Path(__file__).resolve().parent
if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))

from recorded_replay import run_recorded_replay  # noqa: E402


def test_recorded_handshake_and_two_tool_rounds():
    report = run_recorded_replay()
    failures = [f'{name}: {detail}' for name, ok, detail in report.checks if not ok]
    assert not failures, 'Recorded replay checks failed:\n' + '\n'.join(failures)
    assert len(report.checks) >= 20
