"""Controllable time source for authentication session lifecycle.

Production code reads :func:`now` instead of calling ``time.time()`` directly so
that tests can deterministically exercise boundary moments (idle deadline,
absolute lifetime, JWT ``exp``). Tests freeze the clock with :func:`freeze` and
move it forward with :func:`advance`; anything outside tests always sees real
wall-clock time.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager

_frozen_at: float | None = None


def now() -> float:
    """Current Unix timestamp, or the frozen value installed by a test."""
    if _frozen_at is not None:
        return _frozen_at
    return time.time()


def now_int() -> int:
    return int(now())


def freeze(epoch_seconds: float) -> None:
    """Pin the clock to an explicit Unix timestamp (test support)."""
    global _frozen_at
    _frozen_at = float(epoch_seconds)


def reset() -> None:
    """Return to the system clock."""
    global _frozen_at
    _frozen_at = None


def advance(seconds: float) -> None:
    """Move the frozen clock forward; only valid after :func:`freeze`."""
    global _frozen_at
    if _frozen_at is None:
        raise RuntimeError('advance() requires a frozen clock; call freeze() first')
    _frozen_at += seconds


@contextmanager
def frozen_time(epoch_seconds: float) -> Iterator[None]:
    """Freeze time for the duration of the ``with`` block, then restore."""
    global _frozen_at
    previous = _frozen_at
    freeze(epoch_seconds)
    try:
        yield
    finally:
        _frozen_at = previous
