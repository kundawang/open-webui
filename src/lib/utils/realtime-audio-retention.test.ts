import { describe, expect, it, vi } from 'vitest';
import {
	AudioRetention,
	normalizeKeepRecent,
	type AudioDeleteRequest,
	type ConversationItemDeleteEvent
} from './realtime-audio-retention';

/**
 * Recorded six-round voice session. Every round is one committed user audio
 * item (`conversation.item.input_audio_transcription.completed`) whose text is
 * confirmed and whose chat message is persisted before the next round.
 */
const SIX_ROUNDS = ['audio-1', 'audio-2', 'audio-3', 'audio-4', 'audio-5', 'audio-6'];

function recordRound(r: AudioRetention, itemId: string, persisted = true) {
	r.noteTranscript(itemId);
	if (persisted) r.notePersisted(itemId);
}

function recordSixRounds(r: AudioRetention) {
	for (const id of SIX_ROUNDS) recordRound(r, id);
}

describe('normalizeKeepRecent', () => {
	it('defaults to disabled (0) and clamps to the supported range', () => {
		expect(normalizeKeepRecent(0)).toBe(0);
		expect(normalizeKeepRecent('0')).toBe(0);
		expect(normalizeKeepRecent(undefined)).toBe(0);
		expect(normalizeKeepRecent(null)).toBe(0);
		expect(normalizeKeepRecent('abc')).toBe(0);
		expect(normalizeKeepRecent(-3)).toBe(0);
		expect(normalizeKeepRecent(2.9)).toBe(2);
		expect(normalizeKeepRecent('7')).toBe(7);
		expect(normalizeKeepRecent(999)).toBe(100);
	});
});

describe('AudioRetention with N=0 (default)', () => {
	it('keeps every audio item and never sends deletes or blocks responses', () => {
		const onDelete = vi.fn();
		const r = new AudioRetention(0, 1, onDelete);
		recordSixRounds(r);

		expect(r.enabled).toBe(false);
		expect(r.deletes).toEqual([]);
		expect(onDelete).not.toHaveBeenCalled();
		expect(r.isResponseBlocked()).toBe(false);
		expect(r.awaitingConfirmation).toBe(false);
		expect(r.snapshot().live).toEqual(SIX_ROUNDS);
		expect(r.snapshot().retained).toEqual(SIX_ROUNDS);
	});
});

describe('AudioRetention six-round retention', () => {
	it('deletes exactly the oldest N-excess items oldest-first and keeps the newest N', () => {
		const sentCommands: ConversationItemDeleteEvent[] = [];
		const r = new AudioRetention(3, 7, (request: AudioDeleteRequest) =>
			sentCommands.push(request.command)
		);

		recordSixRounds(r);

		// Retained set after six rounds with N=3: audio-4/5/6.
		const snapshot = r.snapshot();
		expect(snapshot.retained).toEqual(['audio-4', 'audio-5', 'audio-6']);
		expect(snapshot.live).toEqual(SIX_ROUNDS);

		// Eviction wave is the three oldest items, planned in turn order.
		expect(r.deletes.map((d) => d.itemId)).toEqual(['audio-1', 'audio-2', 'audio-3']);
		expect(sentCommands.map((e) => e.item_id)).toEqual(['audio-1', 'audio-2', 'audio-3']);
		expect(sentCommands.every((e) => e.type === 'conversation.item.delete')).toBe(true);
		expect(r.deletes.map((d) => d.seq)).toEqual([1, 2, 3]);
		expect(r.deletes.every((d) => d.generation === 7)).toBe(true);

		// The gate stays closed until every deletion is confirmed.
		expect(r.awaitingConfirmation).toBe(true);
		expect(r.isResponseBlocked()).toBe(true);
		expect(snapshot.pending).toEqual(['audio-1', 'audio-2', 'audio-3']);
	});

	it('releases the response gate only after delayed deletion confirmations arrive', () => {
		const r = new AudioRetention(3, 1);
		recordSixRounds(r);

		// First confirmation is delayed; the wave is still unconfirmed.
		expect(r.confirmDeleted('audio-1')?.itemId).toBe('audio-1');
		expect(r.isResponseBlocked()).toBe(true);
		expect(r.snapshot().pending).toEqual(['audio-2', 'audio-3']);
		expect(r.snapshot().deleted).toEqual(['audio-1']);

		// Second confirmation: one delete still outstanding.
		r.confirmDeleted('audio-2');
		expect(r.isResponseBlocked()).toBe(true);
		expect(r.snapshot().pending).toEqual(['audio-3']);

		// Final confirmation opens the gate and updates the retained set.
		r.confirmDeleted('audio-3');
		expect(r.isResponseBlocked()).toBe(false);
		const snapshot = r.snapshot();
		expect(snapshot.live).toEqual(['audio-4', 'audio-5', 'audio-6']);
		expect(snapshot.retained).toEqual(['audio-4', 'audio-5', 'audio-6']);
		expect(snapshot.deleted).toEqual(['audio-1', 'audio-2', 'audio-3']);

		// Duplicate and unknown confirmations are harmless no-ops.
		expect(r.confirmDeleted('audio-1')).toBeUndefined();
		expect(r.confirmDeleted('does-not-exist')).toBeUndefined();
		expect(r.snapshot().pending).toEqual([]);
	});

	it('waits for transcript confirmation and persistence before deleting', () => {
		const r = new AudioRetention(2, 1);

		// Four turns registered, but none persisted yet.
		for (const id of ['a1', 'a2', 'a3', 'a4']) r.noteTranscript(id);
		expect(r.deletes).toEqual([]);
		expect(r.isResponseBlocked()).toBe(false);

		// Persisting only the oldest candidate deletes just that item.
		r.notePersisted('a1');
		expect(r.deletes.map((d) => d.itemId)).toEqual(['a1']);

		// The second candidate becomes deletable once its text is saved.
		r.notePersisted('a2');
		expect(r.deletes.map((d) => d.itemId)).toEqual(['a1', 'a2']);
	});

	it('never deletes an item referenced by an active response or tool chain', () => {
		const r = new AudioRetention(3, 1);

		// Rounds 1-5 complete normally; with N=3 the first two are immediately evicted.
		for (const id of ['audio-1', 'audio-2', 'audio-3', 'audio-4', 'audio-5']) recordRound(r, id);
		expect(r.deletes.map((d) => d.itemId)).toEqual(['audio-1', 'audio-2']);

		// Round 3's delegated tool chain is still running when round 6 arrives,
		// so audio-3 (an eviction candidate) is protected.
		r.protect('audio-3', 'turn:call-3');
		recordRound(r, 'audio-6');

		expect(r.deletes.map((d) => d.itemId)).toEqual(['audio-1', 'audio-2']);
		expect(r.snapshot().protected).toEqual(['audio-3']);
		expect(r.isResponseBlocked()).toBe(true);

		// Confirm the first wave; audio-3 remains live outside the retained set.
		r.confirmDeleted('audio-1');
		r.confirmDeleted('audio-2');
		expect(r.isResponseBlocked()).toBe(false);
		expect(r.snapshot().live).toEqual(['audio-3', 'audio-4', 'audio-5', 'audio-6']);
		expect(r.snapshot().retained).toEqual(['audio-4', 'audio-5', 'audio-6']);

		// The tool continuation settles and releases the reference: audio-3 is
		// now deleted, opening a second confirmation-gated wave.
		r.unprotect('turn:call-3');
		expect(r.deletes.map((d) => d.itemId)).toEqual(['audio-1', 'audio-2', 'audio-3']);
		expect(r.snapshot().pending).toEqual(['audio-3']);
		expect(r.isResponseBlocked()).toBe(true);

		r.confirmDeleted('audio-3');
		expect(r.snapshot().live).toEqual(['audio-4', 'audio-5', 'audio-6']);
		expect(r.snapshot().retained).toEqual(['audio-4', 'audio-5', 'audio-6']);
	});

	it('skips a protected oldest candidate while still evicting eligible newer candidates', () => {
		const r = new AudioRetention(1, 1);
		recordRound(r, 'x1');
		r.protect('x1', 'response:r1');
		recordRound(r, 'x2');
		recordRound(r, 'x3');

		// N=1 keeps only x3; eviction candidates are x1 and x2. x1 is referenced,
		// so only x2 is deleted.
		expect(r.deletes.map((d) => d.itemId)).toEqual(['x2']);
		expect(r.snapshot().protected).toEqual(['x1']);

		// Releasing the response reference deletes x1 afterwards.
		r.unprotect('response:r1');
		expect(r.deletes.map((d) => d.itemId)).toEqual(['x2', 'x1']);
	});

	it('does not let a rejected delete stall the response gate', () => {
		const r = new AudioRetention(2, 1);
		recordSixRounds(r);
		expect(r.snapshot().pending).toHaveLength(4);

		r.deleteRejected('audio-1');
		expect(r.snapshot().pending).toEqual(['audio-2', 'audio-3', 'audio-4']);
		expect(r.isResponseBlocked()).toBe(true);
		// The rejected item is not retried automatically.
		expect(r.deletes.filter((d) => d.itemId === 'audio-1')).toHaveLength(1);
	});
});

describe('AudioRetention reconnect isolation', () => {
	it('scopes records and delete generations to the new session and never touches same-named items', () => {
		const oldSession = new AudioRetention(3, 1);
		recordSixRounds(oldSession);
		// All three confirmations are deliberately delayed (the reconnect happens first).
		expect(oldSession.snapshot().pending).toEqual(['audio-1', 'audio-2', 'audio-3']);

		// Reconnect opens a fresh provider session; the recorded script reuses the
		// same item ids (the fixture's "same-named items" in the new session).
		const newSession = new AudioRetention(3, 2);
		recordSixRounds(newSession);

		expect(newSession.deletes.map((d) => d.itemId)).toEqual(['audio-1', 'audio-2', 'audio-3']);
		expect(newSession.deletes.every((d) => d.generation === 2)).toBe(true);

		// A confirmation arriving for the new session resolves only new-session state.
		const confirmed = newSession.confirmDeleted('audio-1');
		expect(confirmed?.generation).toBe(2);
		expect(newSession.snapshot().pending).toEqual(['audio-2', 'audio-3']);

		// The old session's pending wave is untouched by new-session events.
		expect(oldSession.snapshot().pending).toEqual(['audio-1', 'audio-2', 'audio-3']);
		const stale = oldSession.confirmDeleted('audio-1');
		expect(stale?.generation).toBe(1);

		// A controller that never saw an id ignores its confirmation entirely.
		const fresh = new AudioRetention(3, 3);
		expect(fresh.confirmDeleted('audio-1')).toBeUndefined();
		expect(fresh.snapshot().pending).toEqual([]);
	});
});
