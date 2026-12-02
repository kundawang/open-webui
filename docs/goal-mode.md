# Bounded Goal Mode (`/goal`)

Bounded goal mode lets the assistant work toward a single, explicit objective
autonomously — chaining model turns and tool calls — until the work is done or
a configured budget is exhausted, without the user re-prompting each turn.

## Usage

Start a goal from the chat input:

```
/goal <objective>
```

Optional budgets may be set with flags (any order, before the objective):

```
/goal steps=10 tools=30 minutes=20 migrate the legacy auth module to the new package
```

- `steps=N` — maximum number of model turns (default `25`, hard cap `100`).
- `tools=N` — maximum number of tool calls across the whole goal (default
  `100`, hard cap `500`).
- `minutes=N` — wall-clock budget in minutes (default `15`, hard cap `60`;
  `min`/`mins` aliases accepted).
- `0` means "no limit" for that budget.

A wall-clock safety timer (re-armed on reload) ends a goal whose deadline
passes while a turn is still in flight, so a lost socket event cannot leave a
goal running forever.

Control commands:

| Command        | Effect                                                    |
| -------------- | --------------------------------------------------------- |
| `/goal:stop`   | Stop the running goal (also reachable from the banner).  |
| `/goal:resume` | Resume a goal paused by an intervening user message.     |
| `/goal:status` | Print the objective, status, step/tool usage and reason. |

## How the model signals completion

A goal does **not** end when a reply finishes. Each goal turn is given a system
suffix instructing the model to end with an explicit fenced marker:

````
```goal-status
{"status": "completed", "summary": "one-line summary"}
```
````

Only a valid `goal-status` block with `"status": "completed"` ends the goal
successfully. Plain prose, malformed JSON, or `"status": "blocked"` do not.
Absent a marker, the scheduler starts another turn until a budget is reached.

## Stop conditions

The goal status (`GoalState.status`) is one of:

- `running`
- `completed` — model emitted the completion marker.
- `step_budget` — every allowed turn was used.
- `tool_budget` — the tool-call cap was reached.
- `timeout` — the wall-clock deadline elapsed.
- `stopped` — the user stopped it.
- `failed` — a turn errored or was cancelled; the reason is stored and shown.

Terminal states never transition again, so a late or replayed event cannot
revive a finished goal.

## Idempotency and reconnect safety

Each turn is an ordinary persisted user/assistant message pair, so the whole
loop is reconstructible from the chat transcript after a reload or socket
reconnect. In addition:

- `GoalState.completedTurnIds` is an idempotency ledger of assistant message
  ids whose turn has already been advanced from. A replayed completion event
  for a ledgered id is a no-op — no new turn and no duplicate tool call.
- The tool-call counter reconciles against the transcript as the source of
  truth and only moves upward, so replayed stream deltas cannot double count.
- On load, an in-flight turn whose assistant message is already `done` is
  finalized exactly as a live event would be; a turn whose placeholder never
  reached the server has its step rolled back and is rescheduled.

Goal state is persisted under the `goal` key of the chat record (top-level
merge, so history is never overwritten by a goal write).

## Plain messages are not swallowed

Sending a normal message while a goal runs pauses goal scheduling. The message
is answered on its own (queueing like any other message when a reply is in
flight), and the goal resumes automatically once that answer settles, or
manually via `/goal:resume`. Goal-generated directive messages carry
`meta.goal_directive = true` to distinguish them from user input.

## Code layout

- `src/lib/utils/goalMode.ts` — pure state machine and command parsing
  (no Svelte/network dependencies; fully unit-tested in
  `src/lib/utils/goalMode.test.ts`).
- `src/lib/components/chat/Chat.svelte` — orchestration: turn scheduling,
  completion handling, persistence, reconnect reconciliation.
- `src/lib/components/chat/GoalBanner.svelte` — progress/failure UI.
