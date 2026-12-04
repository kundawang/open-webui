import { describe, expect, it, vi } from 'vitest';
import { RealtimeCall } from './realtime';
import { AudioRetention, type AudioRetentionSnapshot } from './realtime-audio-retention';

/**
 * Recorded six-round Bridge call scenario.
 *
 * A scripted provider/bridge event recording drives the real RealtimeCall
 * state machine with a fake WebSocket:
 *  - six spoken rounds with confirmed transcripts (audio-1..audio-6), N=3;
 *  - eviction waves start at round 4 (the oldest item beyond the newest N);
 *    deletion confirmations are delayed, so each gated round-4/5/tool response
 *    must wait for `conversation.item.deleted`;
 *  - round 3 delegates to the chat model (one tool continuation) whose result
 *    settles after round 6, protecting audio-3 until the chain finishes.
 *
 * The test checks the retained audio set and the exact outbound request order.
 */

type OutboundEvent = { type: string } & Record<string, unknown>;

class FakeWebSocket {
	static OPEN = 1;
	readyState = 1;
	sent: OutboundEvent[] = [];
	closed = false;
	onopen: ((event: unknown) => void) | null = null;
	onmessage: ((event: unknown) => void) | null = null;
	onerror: ((event: unknown) => void) | null = null;
	onclose: ((event: unknown) => void) | null = null;

	send(data: string) {
		this.sent.push(JSON.parse(data) as OutboundEvent);
	}
	close() {
		this.closed = true;
	}
}

/** Minimal typed view of the private RealtimeCall surface exercised here. */
interface CallInternals {
	ws: FakeWebSocket | undefined;
	connected: boolean;
	token: string;
	configuration: string;
	clearId: number;
	retention?: AudioRetention;
	event(event: unknown): void;
	audioEvent(data: unknown): void;
	update(): void;
	end(): void;
	send(event: unknown): void;
}

type BridgeMessage = { id: string; done: boolean; output: unknown[]; content: string };

const tick = () => new Promise((resolve) => setTimeout(resolve, 0));

function setupCall(keepRecentAudio = 3) {
	const ws = new FakeWebSocket();
	const messagesById = new Map<string, BridgeMessage>([
		// Round 3's delegated chat turn starts working and completes later.
		['assistant-msg-3', { id: 'assistant-msg-3', done: false, output: [], content: '' }]
	]);
	let userCount = 0;
	const addMessage = vi.fn(async () => `user-msg-${++userCount}`);
	const submit = vi.fn(async () => ({
		status: 'submitted' as const,
		assistantMessageId: 'assistant-msg-3'
	}));
	const options: ConstructorParameters<typeof RealtimeCall>[0] = {
		context: () => ({ modelId: 'chat-model', keepRecentAudio, messages: [] }),
		addMessage,
		submit,
		stop: vi.fn(async () => {}),
		message: (id: string) => messagesById.get(id) ?? { done: true, output: [] },
		visibleText: (message: { content?: string } | null | undefined) => message?.content ?? '',
		saveVoice: vi.fn(async () => {}),
		change: vi.fn(),
		error: vi.fn()
	};
	const call = new RealtimeCall(options);
	const internals = call as unknown as CallInternals;
	internals.ws = ws;
	internals.connected = true;
	// Mirror state set by connect() so flush()->syncModel() does not reconnect.
	internals.token = 'test-token';
	internals.configuration = JSON.stringify([
		options.context().modelId,
		options.context().terminalId,
		options.context().voiceModel,
		options.context().voice
	]);
	// Mirror RealtimeCall.connect()'s session-scoped retention wiring.
	internals.retention = new AudioRetention(keepRecentAudio, 1, (request) =>
		internals.send(request.command)
	);

	const feed = (event: unknown) => internals.event(event);
	const transcript = (itemId: string, text: string) =>
		feed({
			type: 'conversation.item.input_audio_transcription.completed',
			item_id: itemId,
			transcript: text
		});
	const responseCreated = (id: string, metadata: Record<string, unknown> = {}) =>
		feed({ type: 'response.created', response: { id, status: 'completed', metadata } });
	const responseDone = (id: string, status = 'completed') =>
		feed({ type: 'response.done', response: { id, status } });
	const deleted = (itemId: string) => feed({ type: 'conversation.item.deleted', item_id: itemId });
	// Emulate the AudioWorklet's synchronous `cleared` report after stopSpeaking().
	const clearedAck = () =>
		internals.audioEvent({ type: 'cleared', id: internals.clearId, rendered: [] });
	const frameLabel = (event: OutboundEvent): string | null => {
		if (event.type === 'bridge.respond') {
			if (typeof event.item_id === 'string') return `respond:${event.item_id}`;
			if (typeof event.call_id === 'string') return `respond-call:${event.call_id}`;
		}
		if (event.type === 'conversation.item.delete' && typeof event.item_id === 'string')
			return `delete:${event.item_id}`;
		if (event.type === 'bridge.result' && typeof event.call_id === 'string')
			return `result:${event.call_id}`;
		return null;
	};
	const sequence = () => ws.sent.map(frameLabel).filter((label): label is string => label !== null);
	const retentionSnapshot = (): AudioRetentionSnapshot | undefined =>
		internals.retention?.snapshot();

	// The bridge announces the authoritative N before any audio exists.
	feed({
		type: 'bridge.ready',
		sample_rate: 24000,
		model: 'gpt-realtime-test',
		voice: 'marin',
		keep_recent_audio: keepRecentAudio
	});

	return {
		call: internals,
		ws,
		options,
		messagesById,
		feed,
		transcript,
		responseCreated,
		responseDone,
		deleted,
		clearedAck,
		sequence,
		retentionSnapshot,
		tick
	};
}

describe('RealtimeCall audio retention — recorded six rounds', () => {
	it('keeps the newest three audio items and orders deletes before gated responses, with one tool continuation', async () => {
		const h = setupCall(3);
		const {
			transcript,
			responseCreated,
			responseDone,
			deleted,
			clearedAck,
			sequence,
			retentionSnapshot,
			tick
		} = h;

		// Rounds 1-3: ordinary turns. N=3 means no eviction until a fourth item exists.
		for (const [round, item] of [
			[1, 'audio-1'],
			[2, 'audio-2'],
			[3, 'audio-3']
		] as const) {
			transcript(item, `第${round}轮内容`);
			await tick();
			clearedAck();
			expect(sequence()).toContain(`respond:${item}`);
			responseCreated(`r${round}`, { input_item_id: item });
			responseDone(`r${round}`);
		}

		// Round 3's response carried a generate_chat_completion tool call; the
		// delegated chat turn stays in flight and protects audio-3.
		h.feed({
			type: 'response.output_item.done',
			response_id: 'r3',
			item: {
				type: 'function_call',
				status: 'completed',
				name: 'generate_chat_completion',
				call_id: 'call-3',
				arguments: JSON.stringify({ request: '处理第三轮问题' })
			}
		});
		await tick();
		expect(h.options.submit).toHaveBeenCalledOnce();
		expect(retentionSnapshot()?.protected).toEqual(['audio-3']);

		// Round 4: the first eviction wave deletes audio-1. Confirmation is delayed,
		// so the round-4 response must queue behind the delete.
		transcript('audio-4', '第四轮内容');
		await tick();
		clearedAck();
		let seq = sequence();
		expect(seq.indexOf('delete:audio-1')).toBeGreaterThan(-1);
		expect(seq).not.toContain('respond:audio-4');
		expect(retentionSnapshot()).toMatchObject({
			live: ['audio-1', 'audio-2', 'audio-3', 'audio-4'],
			retained: ['audio-2', 'audio-3', 'audio-4'],
			pending: ['audio-1']
		});
		expect(h.call.retention?.isResponseBlocked()).toBe(true);

		// Delete confirmation arrives (with the simulated delay): the gated response goes out.
		deleted('audio-1');
		seq = sequence();
		expect(seq.indexOf('delete:audio-1')).toBeLessThan(seq.indexOf('respond:audio-4'));
		expect(seq).toContain('respond:audio-4');
		responseCreated('r4', { input_item_id: 'audio-4' });
		responseDone('r4');

		// Round 5: the second wave deletes audio-2 and gates respond:audio-5 likewise.
		transcript('audio-5', '第五轮内容');
		await tick();
		clearedAck();
		seq = sequence();
		expect(seq).toContain('delete:audio-2');
		expect(seq).not.toContain('respond:audio-5');
		expect(retentionSnapshot()?.pending).toEqual(['audio-2']);
		deleted('audio-2');
		expect(sequence().indexOf('delete:audio-2')).toBeLessThan(
			sequence().indexOf('respond:audio-5')
		);
		expect(sequence()).toContain('respond:audio-5');
		responseCreated('r5', { input_item_id: 'audio-5' });
		responseDone('r5');

		// Round 6: the next eviction candidate is audio-3, but the active tool chain
		// still references it, so no delete is planned and respond:audio-6 is not gated.
		transcript('audio-6', '第六轮内容');
		await tick();
		clearedAck();
		seq = sequence();
		expect(seq).not.toContain('delete:audio-3');
		expect(seq).toContain('respond:audio-6');
		responseCreated('r6', { input_item_id: 'audio-6' });
		responseDone('r6');

		// Retained set after six rounds: exactly the newest three originals;
		// audio-3 survives only because the tool continuation is still active.
		expect(retentionSnapshot()).toMatchObject({
			live: ['audio-3', 'audio-4', 'audio-5', 'audio-6'],
			retained: ['audio-4', 'audio-5', 'audio-6'],
			deleted: ['audio-1', 'audio-2'],
			pending: [],
			protected: ['audio-3']
		});

		// The chat-model tool answer completes: update() resolves the bridge turn.
		h.messagesById.set('assistant-msg-3', {
			id: 'assistant-msg-3',
			done: true,
			output: [],
			content: '工具续答：第三轮问题的最终答案'
		});
		h.call.update();

		// Releasing the turn reference plans delete:audio-3 before the tool result
		// frame; the continuation response (bridge.respond with call_id) is gated.
		seq = sequence();
		expect(seq.indexOf('delete:audio-3')).toBeLessThan(seq.indexOf('result:call-3'));
		expect(seq).not.toContain('respond-call:call-3');
		expect(retentionSnapshot()?.pending).toEqual(['audio-3']);

		// Confirm audio-3's deletion, then the tool continuation response goes out.
		deleted('audio-3');
		await tick();
		seq = sequence();
		expect(seq.indexOf('delete:audio-3')).toBeLessThan(seq.indexOf('result:call-3'));
		expect(seq.indexOf('result:call-3')).toBeLessThan(seq.indexOf('respond-call:call-3'));
		expect(seq).toContain('respond-call:call-3');

		// The continuation response is created from the call metadata and finishes.
		responseCreated('r3c', { call_id: 'call-3' });
		responseDone('r3c');

		// Final retained set is exactly the newest three original audio items.
		expect(retentionSnapshot()).toMatchObject({
			live: ['audio-4', 'audio-5', 'audio-6'],
			retained: ['audio-4', 'audio-5', 'audio-6'],
			deleted: ['audio-1', 'audio-2', 'audio-3'],
			pending: []
		});
		expect(h.call.retention?.isResponseBlocked()).toBe(false);

		// Exact request order for the whole recorded session.
		expect(sequence()).toEqual([
			'respond:audio-1',
			'respond:audio-2',
			'respond:audio-3',
			'delete:audio-1',
			'respond:audio-4',
			'delete:audio-2',
			'respond:audio-5',
			'respond:audio-6',
			'delete:audio-3',
			'result:call-3',
			'respond-call:call-3'
		]);
	});

	it('with N=0 never sends conversation.item.delete and keeps the legacy request order', async () => {
		const h = setupCall(0);
		const {
			transcript,
			responseCreated,
			responseDone,
			sequence,
			retentionSnapshot,
			tick,
			clearedAck,
			ws
		} = h;

		for (const item of ['audio-1', 'audio-2', 'audio-3', 'audio-4', 'audio-5', 'audio-6']) {
			transcript(item, `round ${item}`);
			await tick();
			clearedAck();
			responseCreated(`r-${item}`, { input_item_id: item });
			responseDone(`r-${item}`);
		}

		expect(sequence().filter((label) => label.startsWith('delete:'))).toEqual([]);
		expect(ws.sent.some((event) => event.type === 'conversation.item.delete')).toBe(false);
		expect(retentionSnapshot()).toMatchObject({ keepRecent: 0, pending: [], deleted: [] });
		// Every round's response request is sent in turn order without retention gating.
		expect(sequence()).toEqual([
			'respond:audio-1',
			'respond:audio-2',
			'respond:audio-3',
			'respond:audio-4',
			'respond:audio-5',
			'respond:audio-6'
		]);
	});

	it('drops retention state on end() so a reconnect starts from an empty session', async () => {
		const h = setupCall(3);
		h.transcript('audio-1', 'one');
		await h.tick();
		expect(h.retentionSnapshot()).toBeTruthy();

		h.call.end();
		expect(h.call.retention).toBeUndefined();
		expect(h.ws.closed).toBe(true);
	});
});
