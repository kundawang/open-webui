/**
 * Bounded retention of committed user-audio items in a Bridge Realtime call.
 *
 * Every spoken turn is committed by server VAD as a conversation item whose
 * original audio stays in the Realtime provider session. Providers cap the
 * number of audio input items a response can carry, so an uninterrupted call
 * can start failing around the fifth or sixth turn even when transcription is
 * still healthy.
 *
 * When `keepRecent` (N) is positive, the oldest audio items beyond the newest
 * N are removed with the supported `conversation.item.delete` session event
 * once:
 *   1. their transcript has been confirmed by the provider,
 *   2. the transcribed text has been persisted in the chat, and
 *   3. no active response or delegated tool chain references the item.
 *
 * Deletion is confirmed by a `conversation.item.deleted` event. The owning call
 * must keep new response creation gated while a deletion wave is unconfirmed
 * (`isResponseBlocked()`), so a response that would cross the provider's audio
 * limit can never be sent before the deletions take effect.
 *
 * The controller is session-scoped: each call connection gets a new generation
 * and a fresh record set. A `conversation.item.deleted` for an unknown id (for
 * example the same item id in a reconnect-created provider session) is ignored,
 * so stale state can never delete items belonging to the new session.
 */

export const AUDIO_RETENTION_DISABLED = 0;
export const MAX_KEEP_RECENT_AUDIO = 100;

export type ConversationItemDeleteEvent = {
	type: 'conversation.item.delete';
	item_id: string;
};

export type AudioDeleteRequest = {
	itemId: string;
	/** Call-session generation that owns this deletion. */
	generation: number;
	/** Monotonic order in which delete commands were planned. */
	seq: number;
	command: ConversationItemDeleteEvent;
};

export type AudioRetentionSnapshot = {
	generation: number;
	keepRecent: number;
	/**
	 * Item ids still believed to exist provider-side (deletion not confirmed),
	 * ordered from oldest turn to newest.
	 */
	live: string[];
	/** The newest `keepRecent` live items the policy preserves. */
	retained: string[];
	/** Delete commands sent but not yet confirmed. */
	pending: string[];
	/** Item ids whose deletion was confirmed. */
	deleted: string[];
	/** Item ids currently protected by an active reference. */
	protected: string[];
};

type AudioItemRecord = {
	id: string;
	/** Monotonic turn order within the session. */
	order: number;
	/** `conversation.item.input_audio_transcription.completed` with text. */
	transcriptConfirmed: boolean;
	/** The user transcript message was saved to the chat. */
	persisted: boolean;
	/** Reference keys (`response:<id>`, `turn:<callId>`) protecting it. */
	references: Set<string>;
	deleteSeq?: number;
	deleteFailed?: boolean;
	deleted: boolean;
};

export function normalizeKeepRecent(value: unknown): number {
	const n = typeof value === 'number' ? value : Number.parseInt(String(value ?? ''), 10);
	if (!Number.isFinite(n) || n <= 0) return AUDIO_RETENTION_DISABLED;
	return Math.min(MAX_KEEP_RECENT_AUDIO, Math.floor(n));
}

export class AudioRetention {
	readonly generation: number;
	keepRecent: number;

	/** Every delete command planned in send order (for inspection/tests). */
	readonly deletes: AudioDeleteRequest[] = [];

	private items = new Map<string, AudioItemRecord>();
	private referenceOwners = new Map<string, string>();
	private pending = new Map<string, AudioDeleteRequest>();
	private confirmed = new Set<string>();
	private order = 0;
	private deleteSeq = 0;
	private readonly onDelete?: (request: AudioDeleteRequest) => void;

	constructor(
		keepRecent: number,
		generation: number,
		onDelete?: (request: AudioDeleteRequest) => void
	) {
		this.generation = generation;
		this.keepRecent = normalizeKeepRecent(keepRecent);
		this.onDelete = onDelete;
	}

	/** N === 0 (the default) disables retention and preserves the old behavior. */
	get enabled(): boolean {
		return this.keepRecent > AUDIO_RETENTION_DISABLED;
	}

	/** True while sent deletes are waiting for `conversation.item.deleted`. */
	get awaitingConfirmation(): boolean {
		return this.pending.size > 0;
	}

	/**
	 * New response creation must wait while a deletion wave is unconfirmed.
	 * Only the owning call's response commands are gated; delete commands
	 * themselves are sent immediately by the planner.
	 */
	isResponseBlocked(): boolean {
		return this.enabled && this.pending.size > 0;
	}

	/** Update N at runtime (e.g. the authoritative value in `bridge.ready`). */
	setKeepRecent(value: unknown): void {
		const next = normalizeKeepRecent(value);
		if (next === this.keepRecent) return;
		this.keepRecent = next;
		this.plan();
	}

	/** Register (or look up) the audio item of a confirmed transcript turn. */
	noteTranscript(itemId: string): void {
		if (!itemId) return;
		const record = this.ensureItem(itemId);
		record.transcriptConfirmed = true;
		this.plan();
	}

	/** Mark the transcript's chat message as persisted. */
	notePersisted(itemId: string): void {
		const record = this.items.get(itemId);
		if (!record) return;
		record.persisted = true;
		this.plan();
	}

	/**
	 * Protect an audio item while a response or delegated tool chain uses it.
	 * The same reference key is idempotent; one key protects exactly one item.
	 */
	protect(itemId: string, reference: string): void {
		if (!itemId || !reference) return;
		const existingOwner = this.referenceOwners.get(reference);
		if (existingOwner === itemId) return;
		if (existingOwner) this.unprotect(reference);
		const record = this.ensureItem(itemId);
		record.references.add(reference);
		this.referenceOwners.set(reference, itemId);
		this.plan();
	}

	/** Release a response/turn reference. Re-plans deletions that were waiting. */
	unprotect(reference: string): void {
		const itemId = this.referenceOwners.get(reference);
		if (!itemId) return;
		this.referenceOwners.delete(reference);
		const record = this.items.get(itemId);
		record?.references.delete(reference);
		this.plan();
	}

	/**
	 * Handle `conversation.item.deleted`. Unknown ids (stale events or a new
	 * provider session reusing an id) are ignored without touching state.
	 */
	confirmDeleted(itemId: string): AudioDeleteRequest | undefined {
		const request = this.pending.get(itemId);
		if (!request) return undefined;
		this.pending.delete(itemId);
		const record = this.items.get(itemId);
		if (record) {
			record.deleted = true;
			record.deleteSeq = undefined;
		}
		this.confirmed.add(itemId);
		this.plan();
		return request;
	}

	/**
	 * Handle a failed delete (provider error). The item is left in place and is
	 * not retried automatically, so the response gate can open instead of
	 * stalling the call on a deletion the provider rejected.
	 */
	deleteRejected(itemId: string): void {
		if (!this.pending.has(itemId)) return;
		this.pending.delete(itemId);
		const record = this.items.get(itemId);
		if (record) {
			record.deleteSeq = undefined;
			record.deleteFailed = true;
		}
		this.plan();
	}

	snapshot(): AudioRetentionSnapshot {
		const liveRecords = [...this.items.values()].filter((record) => !record.deleted);
		const live = liveRecords.map((record) => record.id);
		const retained =
			this.enabled && live.length > this.keepRecent
				? live.slice(live.length - this.keepRecent)
				: [...live];
		return {
			generation: this.generation,
			keepRecent: this.keepRecent,
			live: [...live],
			retained,
			pending: [...this.pending.keys()],
			deleted: [...this.confirmed],
			protected: [...this.items.values()]
				.filter((record) => record.references.size > 0 && !record.deleted)
				.map((record) => record.id)
		};
	}

	/**
	 * Compute the eviction wave: the oldest live items beyond the newest N,
	 * deleting every candidate that is currently safe. Candidates that are not
	 * yet confirmed/persisted or are still referenced are revisited on the next
	 * state change. Delete commands are emitted oldest-first.
	 */
	private plan(): void {
		if (!this.enabled) return;
		const live = [...this.items.values()]
			.filter((record) => !record.deleted)
			.sort((a, b) => a.order - b.order);
		if (live.length <= this.keepRecent) return;
		const eviction = live.slice(0, live.length - this.keepRecent);
		for (const record of eviction) {
			if (record.deleteSeq !== undefined || record.deleteFailed) continue;
			if (!record.transcriptConfirmed || !record.persisted) continue;
			if (record.references.size > 0) continue;
			this.requestDelete(record);
		}
	}

	private ensureItem(itemId: string): AudioItemRecord {
		let record = this.items.get(itemId);
		if (!record) {
			record = {
				id: itemId,
				order: ++this.order,
				transcriptConfirmed: false,
				persisted: false,
				references: new Set(),
				deleted: false
			};
			this.items.set(itemId, record);
		}
		return record;
	}

	private requestDelete(record: AudioItemRecord): void {
		const seq = ++this.deleteSeq;
		const request: AudioDeleteRequest = {
			itemId: record.id,
			generation: this.generation,
			seq,
			command: { type: 'conversation.item.delete', item_id: record.id }
		};
		record.deleteSeq = seq;
		this.pending.set(record.id, request);
		this.deletes.push(request);
		this.onDelete?.(request);
	}
}
