/**
 * Bounded goal mode — pure state machine for a single chat.
 *
 * The user starts a goal with `/goal <objective>`. The assistant then keeps
 * running turns (each turn = one model request plus its tool calls) until the
 * model signals completion, a budget is exhausted, the user stops it, or a
 * turn fails. Every transition here is a pure function so the whole lifecycle
 * can be replayed in unit tests with recorded model/tool response streams.
 */

export type GoalStatus =
	| 'running'
	| 'completed'
	| 'step_budget'
	| 'tool_budget'
	| 'timeout'
	| 'stopped'
	| 'failed';

export interface GoalState {
	/** Version marker so older/newer payloads can be told apart. */
	version: 1;
	status: GoalStatus;
	/** The original objective text typed after `/goal`. */
	objective: string;
	/** Maximum number of model turns. Null means no step limit. */
	maxSteps: number | null;
	/** Maximum number of tool calls across the whole goal. Null means no limit. */
	maxToolCalls: number | null;
	/**
	 * Wall-clock deadline for the whole goal (epoch ms). Null means no time
	 * limit. A turn still in flight when the deadline passes ends the goal as
	 * `timeout` rather than scheduling more work.
	 */
	deadline: number | null;
	/** Number of turns that have been started (0-based before the first turn). */
	steps: number;
	/** Tool calls observed across completed and in-flight turns. */
	toolCalls: number;
	/** Why the goal is no longer running, shown to the user. */
	reason: string | null;
	/** Epoch milliseconds when the goal was created. */
	createdAt: number;
	/** Epoch milliseconds of the last transition. */
	updatedAt: number;
	/**
	 * Idempotency ledger: assistant message ids whose turn has already been
	 * advanced from. A reconnect that replays a completion event for one of
	 * these must not start another turn or re-submit tool calls.
	 */
	completedTurnIds: string[];
	/** Assistant message id of the turn currently in flight, if any. */
	activeTurnId: string | null;
}

export interface GoalBudget {
	maxSteps: number | null;
	maxToolCalls: number | null;
	/** Total wall-clock budget in milliseconds. Null means no time limit. */
	timeoutMs: number | null;
}

export const DEFAULT_GOAL_BUDGET: GoalBudget = { maxSteps: 25, maxToolCalls: 100, timeoutMs: 15 * 60 * 1000 };
/** Hard caps keep a malformed command from scheduling unbounded work. */
export const MAX_GOAL_STEPS_CAP = 100;
export const MAX_GOAL_TOOL_CALLS_CAP = 500;
/** Longest allowed goal: one hour. */
export const MAX_GOAL_TIMEOUT_MS = 60 * 60 * 1000;
const MAX_LEDGER_ENTRIES = 200;

export interface ParsedGoalCommand {
	objective: string;
	budget: GoalBudget;
}

const clampInt = (value: number | null, cap: number): number | null => {
	if (value === null || Number.isNaN(value)) return null;
	return Math.max(0, Math.min(cap, Math.floor(value)));
};

/**
 * Parses `/goal [steps=N] [tools=N] [minutes=N] <objective>`.
 * Flags may appear in any order at the front of the command. A zero or
 * missing value means "no limit" for that budget. Everything left after the
 * flags is the objective and must contain at least one non-whitespace char.
 */
export const parseGoalCommand = (raw: string): ParsedGoalCommand | null => {
	const text = String(raw ?? '').trim();
	if (!text.toLowerCase().startsWith('/goal')) return null;

	let rest = text.slice('/goal'.length).trim();
	let maxSteps = DEFAULT_GOAL_BUDGET.maxSteps;
	let maxToolCalls = DEFAULT_GOAL_BUDGET.maxToolCalls;
	let timeoutMs = DEFAULT_GOAL_BUDGET.timeoutMs;

	const flagPattern = /^(steps|tools|minutes|mins|min)\s*=\s*(\d+)\b/i;
	let match: RegExpMatchArray | null;
	while ((match = rest.match(flagPattern))) {
		const flag = match[1].toLowerCase();
		const value = parseInt(match[2], 10);
		if (flag === 'steps') maxSteps = value === 0 ? null : value;
		else if (flag === 'tools') maxToolCalls = value === 0 ? null : value;
		// minutes=0 disables the wall-clock limit.
		else timeoutMs = value === 0 ? null : value * 60 * 1000;
		rest = rest.slice(match[0].length).trim();
	}

	if (!rest) return null;

	return {
		objective: rest,
		budget: {
			maxSteps: clampInt(maxSteps, MAX_GOAL_STEPS_CAP),
			maxToolCalls: clampInt(maxToolCalls, MAX_GOAL_TOOL_CALLS_CAP),
			timeoutMs:
				timeoutMs === null
					? null
					: Math.max(60 * 1000, Math.min(MAX_GOAL_TIMEOUT_MS, Math.floor(timeoutMs)))
		}
	};
};

export const createGoalState = (
	objective: string,
	budget: GoalBudget,
	now: number = Date.now()
): GoalState => ({
	version: 1,
	status: 'running',
	objective,
	maxSteps: budget.maxSteps,
	maxToolCalls: budget.maxToolCalls,
	deadline: budget.timeoutMs === null ? null : now + budget.timeoutMs,
	steps: 0,
	toolCalls: 0,
	reason: null,
	createdAt: now,
	updatedAt: now,
	completedTurnIds: [],
	activeTurnId: null
});

export const isGoalActive = (goal: GoalState | null | undefined): boolean => goal?.status === 'running';

/** True once the wall-clock deadline has passed (null deadline never expires). */
export const isGoalTimedOut = (goal: GoalState, now: number = Date.now()): boolean =>
	goal.deadline !== null && now >= goal.deadline;

/** A finished goal stays finished — terminal states reject every transition. */
const terminal = (goal: GoalState): boolean => goal.status !== 'running';

const touch = (goal: GoalState, now: number): GoalState => ({ ...goal, updatedAt: now });

/**
 * Records that a new model turn has been submitted. Returns null when the
 * step budget is already exhausted (the caller must not send the request) or
 * when the goal has already finished.
 */
export const beginTurn = (goal: GoalState, turnId: string, now: number = Date.now()): GoalState | null => {
	if (terminal(goal)) return null;
	if (isGoalTimedOut(goal, now)) return null;
	if (goal.maxSteps !== null && goal.steps >= goal.maxSteps) return null;
	return touch(
		{
			...goal,
			steps: goal.steps + 1,
			activeTurnId: turnId
		},
		now
	);
};

/**
 * Reconciles the goal-wide tool counter with the number observed across the
 * transcript so far. The caller passes the running total for the whole goal,
 * so replayed stream events for the same turn cannot double count.
 */
export const observeToolCalls = (
	goal: GoalState,
	goalWideTotal: number,
	now: number = Date.now()
): GoalState => {
	if (terminal(goal)) return goal;
	const next = Math.max(goal.toolCalls, Math.max(0, goalWideTotal));
	return next === goal.toolCalls ? goal : touch({ ...goal, toolCalls: next }, now);
};

export type TurnOutcome =
	| { kind: 'continue'; turnId: string; toolCalls: number }
	| { kind: 'complete'; turnId: string; toolCalls: number; signal?: string }
	| { kind: 'error'; turnId: string; reason: string };

/**
 * Applies a finished turn.
 *
 * - `complete` ends the goal successfully.
 * - `error` ends the goal with the failure reason.
 * - `continue` records the turn in the idempotency ledger and reports whether
 *   another turn may start. When false, `status` names the exhausted budget.
 *
 * A completion event replayed for an already-ledgered turn id is a no-op
 * returning the same state, so reconnects cannot re-submit tool calls.
 */
export const completeTurn = (
	goal: GoalState,
	outcome: TurnOutcome,
	now: number = Date.now()
): { goal: GoalState; shouldContinue: boolean } => {
	if (terminal(goal)) return { goal, shouldContinue: false };
	if (goal.completedTurnIds.includes(outcome.turnId)) {
		return { goal, shouldContinue: false };
	}

	const base = touch(
		{
			...goal,
			activeTurnId: null,
			toolCalls: Math.max(goal.toolCalls, outcome.kind === 'error' ? goal.toolCalls : outcome.toolCalls)
		},
		now
	);

	if (outcome.kind === 'complete') {
		return {
			goal: { ...base, status: 'completed', reason: outcome.signal ?? null },
			shouldContinue: false
		};
	}

	if (outcome.kind === 'error') {
		return {
			goal: { ...base, status: 'failed', reason: outcome.reason },
			shouldContinue: false
		};
	}

	const ledger = [...goal.completedTurnIds, outcome.turnId].slice(-MAX_LEDGER_ENTRIES);
	const ledgered: GoalState = { ...base, completedTurnIds: ledger };

	if (isGoalTimedOut(ledgered, now)) {
		return {
			goal: {
				...ledgered,
				status: 'timeout',
				reason: `Time budget of ${Math.round((ledgered.deadline! - ledgered.createdAt) / 1000)}s reached`
			},
			shouldContinue: false
		};
	}

	if (ledgered.maxToolCalls !== null && ledgered.toolCalls >= ledgered.maxToolCalls) {
		return {
			goal: {
				...ledgered,
				status: 'tool_budget',
				reason: `Tool budget of ${ledgered.maxToolCalls} reached after ${ledgered.toolCalls} calls`
			},
			shouldContinue: false
		};
	}

	if (ledgered.maxSteps !== null && ledgered.steps >= ledgered.maxSteps) {
		return {
			goal: {
				...ledgered,
				status: 'step_budget',
				reason: `Step budget of ${ledgered.maxSteps} reached`
			},
			shouldContinue: false
		};
	}

	return { goal: ledgered, shouldContinue: true };
};

/** User-initiated stop. Idempotent: stopping a finished goal changes nothing. */
export const stopGoal = (goal: GoalState, now: number = Date.now()): GoalState => {
	if (terminal(goal)) return goal;
	return touch(
		{ ...goal, status: 'stopped', reason: 'Stopped by user', activeTurnId: null },
		now
	);
};

/**
 * Ends a goal because its wall-clock deadline passed while a turn was still in
 * flight. Idempotent like {@link stopGoal}.
 */
export const timeoutGoal = (goal: GoalState, now: number = Date.now()): GoalState => {
	if (terminal(goal)) return goal;
	return touch(
		{ ...goal, status: 'timeout', reason: 'Time budget exceeded', activeTurnId: null },
		now
	);
};

/**
 * Detects the model's completion signal in a finished assistant message.
 *
 * The signal is an explicit, machine-readable marker rather than guessing from
 * prose: a fenced ```goal-status block whose JSON has `"status": "completed"`.
 * Anything else (no block, invalid JSON, another status) means "keep going".
 */
export const GOAL_STATUS_FENCE = 'goal-status';

export const detectCompletionSignal = (content: string | undefined | null): { complete: boolean; signal?: string } => {
	if (!content) return { complete: false };
	const pattern = new RegExp('```' + GOAL_STATUS_FENCE + '\\s*([\\s\\S]*?)```', 'i');
	const match = String(content).match(pattern);
	if (!match) return { complete: false };
	try {
		const parsed = JSON.parse(match[1].trim());
		if (parsed?.status === 'completed') {
			const signal = typeof parsed.summary === 'string' ? parsed.summary.trim() : undefined;
			return { complete: true, ...(signal ? { signal } : {}) };
		}
	} catch {
		// Malformed marker: treat as ordinary content, keep the goal running.
	}
	return { complete: false };
};

/**
 * System instructions prepended to every goal turn. They tell the model how to
 * signal completion and that ordinary prose does not end the goal.
 */
export const buildGoalSystemSuffix = (goal: GoalState): string => {
	const timeBudget =
		goal.deadline !== null
			? `at most ${Math.max(1, Math.round((goal.deadline - goal.createdAt) / 60000))} minutes total`
			: null;
	const budgets = [
		goal.maxSteps !== null ? `at most ${goal.maxSteps} turns` : null,
		goal.maxToolCalls !== null ? `at most ${goal.maxToolCalls} tool calls` : null,
		timeBudget
	]
		.filter(Boolean)
		.join(', ');

	return `You are operating in bounded goal mode.
Objective: ${goal.objective}
Work autonomously toward the objective, using tools as needed${budgets ? `, within ${budgets}` : ''}.
The goal does NOT end when you finish writing a reply — it only ends when you emit an explicit completion marker.
When the objective is fully achieved, end your final message with a fenced block exactly like this:
\`\`\`${GOAL_STATUS_FENCE}
{"status": "completed", "summary": "one-line summary of what was accomplished"}
\`\`\`
If the objective cannot be achieved, emit the same block with "status": "blocked" and explain the blocker.
Do not emit the completed marker until the work is actually done.`;
};

/** Counts tool calls (function_call output items) on an assistant message. */
export const countMessageToolCalls = (message: { output?: unknown } | null | undefined): number => {
	if (!message || !Array.isArray(message.output)) return 0;
	return message.output.filter(
		(item: any) => item?.type === 'function_call' || item?.type === 'tool_call'
	).length;
};

export const GOAL_STORAGE_KEY = 'goal';

/** Prefix for goal control commands (/goal:stop, /goal:resume, /goal:status). */
export const GOAL_CONTROL_RE = /^\/goal:(stop|resume|status)\b/i;

/**
 * Parses goal control commands. Returns the action name or null. The plain
 * `/goal <objective>` start command is handled by {@link parseGoalCommand}.
 */
export const parseGoalControlCommand = (raw: string): 'stop' | 'resume' | 'status' | null => {
	const match = String(raw ?? '').trim().match(GOAL_CONTROL_RE);
	return match ? (match[1].toLowerCase() as 'stop' | 'resume' | 'status') : null;
};

/** Guards data loaded from the server/IndexedDB before it touches the engine. */
export const isGoalState = (value: unknown): value is GoalState => {
	if (!value || typeof value !== 'object') return false;
	const candidate = value as Record<string, unknown>;
	return (
		candidate.version === 1 &&
		typeof candidate.objective === 'string' &&
		typeof candidate.status === 'string' &&
		typeof candidate.steps === 'number' &&
		typeof candidate.toolCalls === 'number'
	);
};

/**
 * Repairs a validated state loaded from storage: fills fields added after
 * version 1 shipped so older persisted goals keep working.
 */
export const normalizeGoalState = (value: GoalState): GoalState => ({
	...value,
	deadline: typeof value.deadline === 'number' || value.deadline === null ? value.deadline : null,
	completedTurnIds: Array.isArray(value.completedTurnIds) ? value.completedTurnIds : [],
	activeTurnId: value.activeTurnId ?? null,
	reason: value.reason ?? null,
	maxSteps: value.maxSteps ?? null,
	maxToolCalls: value.maxToolCalls ?? null
});
