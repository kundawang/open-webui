import { describe, expect, it } from 'vitest';
import {
	GOAL_STATUS_FENCE,
	MAX_GOAL_STEPS_CAP,
	MAX_GOAL_TIMEOUT_MS,
	MAX_GOAL_TOOL_CALLS_CAP,
	beginTurn,
	buildGoalSystemSuffix,
	completeTurn,
	countMessageToolCalls,
	createGoalState,
	detectCompletionSignal,
	isGoalActive,
	isGoalState,
	isGoalTimedOut,
	normalizeGoalState,
	observeToolCalls,
	parseGoalCommand,
	parseGoalControlCommand,
	stopGoal,
	timeoutGoal
} from './goalMode';

/**
 * Recorded model/tool response streams. Each entry is one assistant turn as
 * the backend would emit it: text content plus output items describing the
 * tool calls the model made. Tests replay these through the same state
 * machine the UI drives, without any network or Svelte involvement.
 */
const toolCall = (id: string, name: string) => ({
	type: 'function_call',
	id,
	call_id: id,
	name,
	arguments: '{}',
	status: 'completed'
});

const recordedStreams = {
	// Turn 1 calls a tool, turn 2 reports completion.
	completedInTwo: [
		{
			content: 'Looking up the current status first.',
			output: [toolCall('call-1', 'get_status')]
		},
		{
			content: `All done — the objective is achieved.\n\`\`\`${GOAL_STATUS_FENCE}\n{"status": "completed", "summary": "status verified"}\n\`\`\``,
			output: []
		}
	],
	// Every turn calls two tools and never emits a completion marker.
	neverFinishes: (turns: number) =>
		Array.from({ length: turns }, (_, i) => ({
			content: `Working on step ${i + 1}.`,
			output: [toolCall(`call-${i + 1}a`, 'search'), toolCall(`call-${i + 1}b`, 'write_file')]
		}))
};

describe('parseGoalCommand', () => {
	it('parses a plain objective with default budgets', () => {
		const parsed = parseGoalCommand('/goal refactor the goal parser');
		expect(parsed?.objective).toBe('refactor the goal parser');
		expect(parsed?.budget.maxSteps).toBe(25);
		expect(parsed?.budget.maxToolCalls).toBe(100);
		// Default wall-clock budget is 15 minutes.
		expect(parsed?.budget.timeoutMs).toBe(15 * 60 * 1000);
	});

	it('parses step and tool budgets in any flag order', () => {
		const budget = parseGoalCommand('/goal tools=10 steps=3 ship it')?.budget;
		expect(budget?.maxSteps).toBe(3);
		expect(budget?.maxToolCalls).toBe(10);
		expect(parseGoalCommand('/goal STEPS = 5 do work')?.objective).toBe('do work');
	});

	it('parses a minutes time budget and accepts min/mins aliases', () => {
		expect(parseGoalCommand('/goal minutes=2 work')?.budget.timeoutMs).toBe(2 * 60 * 1000);
		expect(parseGoalCommand('/goal mins=2 work')?.budget.timeoutMs).toBe(2 * 60 * 1000);
		expect(parseGoalCommand('/goal min=2 work')?.budget.timeoutMs).toBe(2 * 60 * 1000);
	});

	it('treats a zero budget as unlimited and caps oversized values', () => {
		expect(parseGoalCommand('/goal steps=0 tools=0 minutes=0 run forever')?.budget).toEqual({
			maxSteps: null,
			maxToolCalls: null,
			timeoutMs: null
		});
		const capped = parseGoalCommand(
			`/goal steps=${MAX_GOAL_STEPS_CAP + 50} tools=${MAX_GOAL_TOOL_CALLS_CAP + 50} minutes=9999 x`
		);
		expect(capped?.budget.maxSteps).toBe(MAX_GOAL_STEPS_CAP);
		expect(capped?.budget.maxToolCalls).toBe(MAX_GOAL_TOOL_CALLS_CAP);
		expect(capped?.budget.timeoutMs).toBe(MAX_GOAL_TIMEOUT_MS);
	});

	it('rejects non-goal commands and goals without an objective', () => {
		expect(parseGoalCommand('/compact history')).toBeNull();
		expect(parseGoalCommand('/goal')).toBeNull();
		expect(parseGoalCommand('/goal steps=5')).toBeNull();
	});
});

describe('goal lifecycle with recorded streams', () => {
	it('runs until the model completion signal and stops scheduling turns', () => {
		let goal = createGoalState('verify status', { maxSteps: 10, maxToolCalls: 10, timeoutMs: null });
		const turnIds = ['assistant-1', 'assistant-2'];
		const outcomes: string[] = [];

		for (const turn of recordedStreams.completedInTwo) {
			const next = beginTurn(goal, turnIds[goal.steps]);
		expect(next).not.toBeNull();
			goal = next!;
			const toolCalls = countMessageToolCalls(turn);
			goal = observeToolCalls(goal, goal.toolCalls + toolCalls);
			const signal = detectCompletionSignal(turn.content);
			const result = completeTurn(goal, {
				kind: signal.complete ? 'complete' : 'continue',
				turnId: goal.activeTurnId!,
				toolCalls: goal.toolCalls,
				...(signal.signal ? { signal: signal.signal } : {})
			});
			goal = result.goal;
			outcomes.push(result.shouldContinue ? 'continue' : 'stop');
		}

		expect(outcomes).toEqual(['continue', 'stop']);
		expect(goal.status).toBe('completed');
		expect(goal.steps).toBe(2);
		expect(goal.toolCalls).toBe(1);
		expect(goal.reason).toBe('status verified');
		expect(goal.completedTurnIds).toEqual(['assistant-1']);
		expect(isGoalActive(goal)).toBe(false);
	});

	it('stops at the step budget even without a completion signal', () => {
		let goal = createGoalState('keep going', { maxSteps: 3, maxToolCalls: null, timeoutMs: null });
		const stream = recordedStreams.neverFinishes(4);

		for (let i = 0; i < 4; i++) {
			const turnId = `assistant-${i + 1}`;
			const started = beginTurn(goal, turnId);
			if (i === 3) {
				// Fourth turn must never be submitted: the budget was hit at turn 3.
				expect(started).toBeNull();
				break;
			}
			goal = started!;
			goal = observeToolCalls(goal, goal.toolCalls + countMessageToolCalls(stream[i]));
			const result = completeTurn(goal, {
				kind: 'continue',
				turnId,
				toolCalls: goal.toolCalls
			});
			goal = result.goal;
		}

		expect(goal.status).toBe('step_budget');
		expect(goal.steps).toBe(3);
		expect(goal.reason).toContain('Step budget of 3');
	});

	it('stops at the tool budget and records the failure reason', () => {
		let goal = createGoalState('heavy tool use', { maxSteps: null, maxToolCalls: 3, timeoutMs: null });
		const stream = recordedStreams.neverFinishes(2);

		for (let i = 0; i < 2; i++) {
			const turnId = `assistant-${i + 1}`;
			goal = beginTurn(goal, turnId)!;
			goal = observeToolCalls(goal, goal.toolCalls + countMessageToolCalls(stream[i]));
			const result = completeTurn(goal, {
				kind: 'continue',
				turnId,
				toolCalls: goal.toolCalls
			});
			goal = result.goal;
			if (goal.status !== 'running') break;
		}

		expect(goal.status).toBe('tool_budget');
		expect(goal.toolCalls).toBe(4);
		expect(goal.reason).toContain('Tool budget of 3');
	});

	it('marks the goal failed when a turn errors and keeps the reason', () => {
		let goal = createGoalState('fragile task', { maxSteps: 5, maxToolCalls: 5, timeoutMs: null });
		goal = beginTurn(goal, 'assistant-1')!;
		const result = completeTurn(goal, {
			kind: 'error',
			turnId: 'assistant-1',
			reason: 'Server connection failed'
		});
		goal = result.goal;

		expect(goal.status).toBe('failed');
		expect(goal.reason).toBe('Server connection failed');
		expect(result.shouldContinue).toBe(false);
		// No further turns may start from a terminal goal.
		expect(beginTurn(goal, 'assistant-2')).toBeNull();
	});

	it('honors a user stop between turns', () => {
		let goal = createGoalState('stoppable', { maxSteps: 5, maxToolCalls: 5, timeoutMs: null });
		goal = beginTurn(goal, 'assistant-1')!;
		goal = completeTurn(goal, { kind: 'continue', turnId: 'assistant-1', toolCalls: 0 }).goal;
		expect(isGoalActive(goal)).toBe(true);

		goal = stopGoal(goal);
		expect(goal.status).toBe('stopped');
		expect(goal.reason).toBe('Stopped by user');
		// Stopping again is a no-op, and a late completion event cannot revive it.
		const stoppedAgain = stopGoal(goal);
		expect(stoppedAgain).toBe(goal);
		expect(
			completeTurn(stoppedAgain, { kind: 'complete', turnId: 'assistant-2', toolCalls: 0 }).shouldContinue
		).toBe(false);
	});

	it('is idempotent across a reconnect: replaying a ledgered turn does nothing', () => {
		let goal = createGoalState('reconnect safe', { maxSteps: 4, maxToolCalls: 10, timeoutMs: null });
		goal = beginTurn(goal, 'assistant-1')!;
		goal = observeToolCalls(goal, 2);
		const first = completeTurn(goal, { kind: 'continue', turnId: 'assistant-1', toolCalls: 2 });
		expect(first.shouldContinue).toBe(true);
		goal = first.goal;

		// Page reloads and the backend replays the completion event for the
		// same assistant message, including its tool calls a second time.
		const replay = completeTurn(goal, { kind: 'continue', turnId: 'assistant-1', toolCalls: 2 });
		expect(replay.goal).toBe(goal);
		expect(replay.shouldContinue).toBe(false);
		expect(goal.steps).toBe(1);
		expect(goal.toolCalls).toBe(2);

		// Stream deltas replayed before the completion event also cannot inflate counts.
		const reobserved = observeToolCalls(goal, 2);
		expect(reobserved).toBe(goal);
	});

	it('counts only function_call output items', () => {
		expect(
			countMessageToolCalls({
				output: [
					{ type: 'reasoning', content: 'thinking' },
					toolCall('c1', 'a'),
					{ type: 'function_call_output', call_id: 'c1', output: [] },
					toolCall('c2', 'b')
				]
			})
		).toBe(2);
		expect(countMessageToolCalls(null)).toBe(0);
		expect(countMessageToolCalls({ output: 'not-an-array' })).toBe(0);
	});
});

describe('detectCompletionSignal', () => {
	it('recognizes the fenced completed marker', () => {
		const result = detectCompletionSignal(
			`Prose before.\n\`\`\`${GOAL_STATUS_FENCE}\n{"status":"completed","summary":"done"}\n\`\`\``
		);
		expect(result).toEqual({ complete: true, signal: 'done' });
	});

	it('does not treat blocked markers, malformed JSON, or plain prose as completion', () => {
		expect(detectCompletionSignal('I am done talking.').complete).toBe(false);
		expect(
			detectCompletionSignal(`\`\`\`${GOAL_STATUS_FENCE}\n{not json}\n\`\`\``).complete
		).toBe(false);
		expect(
			detectCompletionSignal(`\`\`\`${GOAL_STATUS_FENCE}\n{"status":"blocked"}\n\`\`\``).complete
		).toBe(false);
	});
});

describe('buildGoalSystemSuffix', () => {
	it('includes the objective and the configured budgets', () => {
		const suffix = buildGoalSystemSuffix(createGoalState('the objective', { maxSteps: 4, maxToolCalls: 9, timeoutMs: null }));
		expect(suffix).toContain('the objective');
		expect(suffix).toContain('4 turns');
		expect(suffix).toContain('9 tool calls');
		expect(suffix).toContain(GOAL_STATUS_FENCE);
	});
});

describe('isGoalState', () => {
	it('accepts valid persisted state and rejects junk', () => {
		expect(isGoalState(createGoalState('x', { maxSteps: 1, maxToolCalls: 1, timeoutMs: null }))).toBe(true);
		expect(isGoalState(null)).toBe(false);
		expect(isGoalState({})).toBe(false);
		expect(isGoalState({ version: 1, objective: 'x' })).toBe(false);
	});
});

describe('timeout handling', () => {
	const T0 = 1_000_000;

	it('marks a goal timed out once the deadline passes and blocks further turns', () => {
		let goal = createGoalState('slow', { maxSteps: 5, maxToolCalls: null, timeoutMs: 1000 }, T0);
		expect(goal.deadline).toBe(T0 + 1000);
		expect(isGoalTimedOut(goal, T0 + 999)).toBe(false);
		expect(isGoalTimedOut(goal, T0 + 1000)).toBe(true);

		goal = beginTurn(goal, 't1', T0 + 200)!;
		// A turn that finishes after the deadline ends the goal as timeout.
		const result = completeTurn(goal, { kind: 'continue', turnId: 't1', toolCalls: 0 }, T0 + 1100);
		goal = result.goal;
		expect(goal.status).toBe('timeout');
		expect(result.shouldContinue).toBe(false);
		expect(beginTurn(goal, 't2', T0 + 1200)).toBeNull();
	});

	it('timeoutGoal is idempotent and a null deadline never expires', () => {
		const timed = createGoalState('bounded', { maxSteps: 5, maxToolCalls: 5, timeoutMs: 1000 }, T0);
		const stopped = timeoutGoal(timed, T0 + 2000);
		expect(stopped.status).toBe('timeout');
		expect(timeoutGoal(stopped, T0 + 3000)).toBe(stopped);

		const unbounded = createGoalState('forever', { maxSteps: null, maxToolCalls: null, timeoutMs: null }, T0);
		expect(isGoalTimedOut(unbounded, T0 + 10_000_000)).toBe(false);
	});

	it('normalizeGoalState repairs legacy state missing the deadline field', () => {
		const legacy = { ...createGoalState('old', { maxSteps: 2, maxToolCalls: 2, timeoutMs: null }, T0) };
		delete (legacy as any).deadline;
		expect(isGoalState(legacy)).toBe(true);
		const fixed = normalizeGoalState(legacy);
		expect(fixed.deadline).toBeNull();
		expect(Array.isArray(fixed.completedTurnIds)).toBe(true);
	});
});

describe('parseGoalControlCommand', () => {
	it('parses stop, resume and status case-insensitively with surrounding whitespace', () => {
		expect(parseGoalControlCommand('/goal:stop')).toBe('stop');
		expect(parseGoalControlCommand('  /GOAL:RESUME ')).toBe('resume');
		expect(parseGoalControlCommand('/goal:status')).toBe('status');
	});

	it('does not confuse the start command or unrelated text with control commands', () => {
		expect(parseGoalControlCommand('/goal do work')).toBeNull();
		expect(parseGoalControlCommand('/goal:stopthat')).toBeNull();
		expect(parseGoalControlCommand('hello')).toBeNull();
	});
});
