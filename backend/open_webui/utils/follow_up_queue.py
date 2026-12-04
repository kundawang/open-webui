"""Queue-aware policy for the post-reply follow-up suggestion task.

The follow-up ("suggested next question") small-model call is launched by
``background_tasks_handler`` once the reply stream has ended.  The decision
in this module is evaluated at that launch point from the *live* queue state,
so a message that was queued while the reply streamed and cancelled before
the stream ended is observed as "queue empty" and follow-ups run again.

The per-user switch ``skipFollowUpsWhenQueuePending`` is persisted in the
user's Interface settings (``user.settings.ui``) and defaults to ``False``.
The admin global follow-up kill switch (``task.follow_up.enable``) and the
per-request task flag keep their existing priority and can never be
overridden by the new switch.
"""

from __future__ import annotations

from typing import Any

#: User-UI setting key (camelCase, like ``autoFollowUps`` /
#: ``enableMessageQueue``) stored in ``UserSettings.ui``.
FOLLOW_UP_QUEUE_SKIP_SETTING = 'skipFollowUpsWhenQueuePending'


def user_skips_follow_ups_for_queue(user_settings: Any) -> bool:
    """Read the per-user opt-in switch.

    Accepts the persisted ``UserSettings`` pydantic model, its raw ``dict``
    form (``{'ui': {...}}``), or the ``ui`` dict itself.  Anything missing or
    non-true means the switch is off, matching the documented default.
    """
    ui: Any = None
    if isinstance(user_settings, dict):
        # Raw persisted shape: {'ui': {<interface settings>}}.  A bare ui
        # mapping is accepted too.
        ui = user_settings.get('ui', user_settings)
    else:
        ui = getattr(user_settings, 'ui', None)

    if not isinstance(ui, dict):
        return False
    return ui.get(FOLLOW_UP_QUEUE_SKIP_SETTING) is True


def follow_up_launch_allowed(
    *,
    task_requested: bool,
    global_enabled: bool,
    user_queue_skip_enabled: bool,
    queue_pending: bool,
) -> bool:
    """Pure launch decision for the follow-up generation task.

    Priority, highest first:

    1. ``task_requested`` — the request's ``background_tasks.follow_up_generation``
       flag (the existing per-user auto-follow-up preference for this turn).
    2. ``global_enabled`` — the admin global ``task.follow_up.enable`` switch;
       when it is off the small model is never called, whatever the new
       per-user switch says.
    3. ``user_queue_skip_enabled and queue_pending`` — the new opt-in: skip
       only while a user message is still pending in the chat queue at the
       stream-end launch point.  Once the queue is cleared (drained or
       cancelled) ``queue_pending`` is false and follow-ups resume.
    """
    if not task_requested:
        return False
    if not global_enabled:
        return False
    if user_queue_skip_enabled and queue_pending:
        return False
    return True
