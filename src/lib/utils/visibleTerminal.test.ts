import { describe, expect, it } from 'vitest';
import { findVisibleTerminalTab, normalizeVisibleTerminalEvent } from './visibleTerminal';

describe('normalizeVisibleTerminalEvent', () => {
	it('passes an authorized event through with normalized fields', () => {
		const result = normalizeVisibleTerminalEvent(
			{
				session_id: 'pty-1',
				machine_id: 'machine-42',
				command: 'npm install',
				title: 'Install',
				workdir: '/srv/app',
				input_delivered: true
			},
			'machine-42'
		);
		expect(result).toEqual({
			sessionId: 'pty-1',
			machineId: 'machine-42',
			command: 'npm install',
			title: 'Install',
			workdir: '/srv/app',
			inputDelivered: true
		});
	});

	it('falls back to the selected machine when the event omits machine_id', () => {
		const result = normalizeVisibleTerminalEvent({ session_id: 'pty-2', command: 'ls' }, 'machine-7');
		expect(result?.machineId).toBe('machine-7');
		expect(result?.inputDelivered).toBe(true);
	});

	it('rejects an event for a different machine (identity guard)', () => {
		const result = normalizeVisibleTerminalEvent(
			{ session_id: 'pty-3', machine_id: 'other-machine' },
			'machine-42'
		);
		expect(result).toBeNull();
	});

	it('rejects an event without a session id', () => {
		expect(normalizeVisibleTerminalEvent({ machine_id: 'machine-42' }, 'machine-42')).toBeNull();
		expect(normalizeVisibleTerminalEvent(null, 'machine-42')).toBeNull();
	});

	it('rejects when no machine can be established', () => {
		expect(normalizeVisibleTerminalEvent({ session_id: 'pty-4' }, null)).toBeNull();
	});

	it('marks failed input delivery explicitly', () => {
		const result = normalizeVisibleTerminalEvent(
			{ session_id: 'pty-5', machine_id: 'm', input_delivered: false },
			'm'
		);
		expect(result?.inputDelivered).toBe(false);
	});
});

describe('findVisibleTerminalTab', () => {
	const tabs = [
		{ id: 'a', kind: 'terminal', sessionId: 'pty-1' },
		{ id: 'b', kind: 'files', sessionId: 'pty-1' },
		{ id: 'c', kind: 'terminal', sessionId: 'pty-2' }
	];

	it('finds the terminal tab bound to a session, ignoring other kinds', () => {
		expect(findVisibleTerminalTab(tabs, 'pty-1')?.id).toBe('a');
	});

	it('returns undefined for an unknown session so a new tab is opened', () => {
		expect(findVisibleTerminalTab(tabs, 'pty-999')).toBeUndefined();
	});

	it('is the basis for reconnect identity: same session id resolves to the same tab', () => {
		// A reconnected page reuses the persisted sessionId; the lookup must be stable.
		const first = findVisibleTerminalTab(tabs, 'pty-2');
		const second = findVisibleTerminalTab(tabs, 'pty-2');
		expect(first).toBe(second);
		expect(second?.id).toBe('c');
	});
});
