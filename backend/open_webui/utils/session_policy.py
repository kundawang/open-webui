"""Idle timeout and absolute maximum lifetime policy for browser sessions.

A single JWT ``exp`` cannot express two rules at once, so when either limit is
enabled the login path also creates an ``auth_session`` row carrying:

* ``expires_at`` — the sliding *idle* deadline, pushed forward by activity;
* ``absolute_expires_at`` — the fixed ceiling measured from first authentication,
  which activity is never allowed to move.

When neither limit is configured the historical single-JWT behavior is kept:
no session row is created and tokens are validated exactly as before.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from open_webui.models.config import Config
from open_webui.utils.misc import parse_duration
from open_webui.utils.session_clock import now_int

# Placeholder used for rows that have no sliding deadline; far enough away that
# real sessions never reach it but small enough to stay inside INTEGER/bigint.
FAR_FUTURE = 60 * 60 * 24 * 365 * 100  # ~100 years


@dataclass(frozen=True)
class WebSessionPolicy:
    idle: timedelta | None
    absolute: timedelta | None

    @property
    def enabled(self) -> bool:
        return self.idle is not None or self.absolute is not None

    def deadlines(self, auth_time: int) -> tuple[int | None, int | None, int]:
        """Return ``(idle_deadline, absolute_deadline, row_expires_at)``.

        ``row_expires_at`` is always concrete (the table column is NOT NULL) and
        doubles as the cleanup timestamp for expired rows.
        """
        current = now_int()
        idle_deadline = current + int(self.idle.total_seconds()) if self.idle is not None else None
        absolute_deadline = (
            auth_time + int(self.absolute.total_seconds()) if self.absolute is not None else None
        )
        candidates = [value for value in (idle_deadline, absolute_deadline) if value is not None]
        row_expires_at = min(candidates) if candidates else current + FAR_FUTURE
        return idle_deadline, absolute_deadline, row_expires_at

    def access_token_lifetime(self, auth_time: int, jwt_expiry: timedelta | None) -> timedelta:
        """Lifetime of the next access token, bounded by every active deadline."""
        current = now_int()
        seconds: list[int] = []
        if jwt_expiry is not None:
            seconds.append(int(jwt_expiry.total_seconds()))
        if self.idle is not None:
            seconds.append(int(self.idle.total_seconds()))
        if self.absolute is not None:
            remaining = auth_time + int(self.absolute.total_seconds()) - current
            seconds.append(max(remaining, 0))
        if not seconds:
            # Mirrors the legacy no-expiry token (JWT_EXPIRES_IN=-1).
            return timedelta(seconds=FAR_FUTURE)
        return timedelta(seconds=max(min(seconds), 1))


def _parse_optional_duration(raw) -> timedelta | None:
    """Parse an admin-supplied duration; empty/'-1'/'0' disables the limit."""
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        return None
    return parse_duration(raw.strip())


async def get_web_session_policy() -> WebSessionPolicy:
    values = await Config.get_many('auth.session_idle_timeout', 'auth.session_absolute_timeout')
    idle = _parse_optional_duration(values.get('auth.session_idle_timeout'))
    absolute = _parse_optional_duration(values.get('auth.session_absolute_timeout'))
    if idle is not None and idle.total_seconds() < 1:
        raise ValueError('SESSION_IDLE_TIMEOUT must be at least 1 second')
    if absolute is not None and absolute.total_seconds() < 1:
        raise ValueError('SESSION_ABSOLUTE_TIMEOUT must be at least 1 second')
    if idle is not None and absolute is not None and absolute < idle:
        raise ValueError('SESSION_ABSOLUTE_TIMEOUT must be at least SESSION_IDLE_TIMEOUT')
    return WebSessionPolicy(idle=idle, absolute=absolute)
