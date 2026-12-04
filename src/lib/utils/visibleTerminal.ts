/**
 * Pure helpers for model-opened visible terminals.
 *
 * Kept free of Svelte/store/API imports so the event-normalization and session-identity
 * rules can be unit-tested in isolation (see machines.visible-terminal.test.ts).
 */

/** Payload of a machine:open_visible_terminal event, normalized to camelCase UI fields. */
export type VisibleTerminalEvent = {
	sessionId: string;
	machineId: string;
	command: string;
	title?: string;
	workdir?: string;
	inputDelivered: boolean;
};

/**
 * Normalize the backend event into the tab-opening contract.
 *
 * Returns null when the event carries no session, or names a machine that is not the
 * chat's selected one. That machine check is the identity guard: a tab is only opened on
 * the connection whose authorization created the session.
 */
export const normalizeVisibleTerminalEvent = (
	data: Record<string, any> | null | undefined,
	selectedMachineId: string | null
): VisibleTerminalEvent | null => {
	if (!data || typeof data.session_id !== 'string' || !data.session_id) return null;
	const machineId =
		(typeof data.machine_id === 'string' && data.machine_id) || selectedMachineId || '';
	if (!machineId) return null;
	if (selectedMachineId && data.machine_id && data.machine_id !== selectedMachineId) return null;
	return {
		sessionId: data.session_id,
		machineId,
		command: typeof data.command === 'string' ? data.command : '',
		...(typeof data.title === 'string' && data.title ? { title: data.title } : {}),
		...(typeof data.workdir === 'string' && data.workdir ? { workdir: data.workdir } : {}),
		inputDelivered: data.input_delivered !== false
	};
};

/** Minimal tab shape the identity lookup needs (see Tabs/tabs.ts). */
export type TerminalTabLike = { id?: string; kind?: string; sessionId?: string };

/**
 * Find an open terminal tab already bound to this PTY session.
 *
 * On a reconnect or a replayed event this must resolve to the existing shell so the page
 * resumes the same session and output instead of cloning a second terminal.
 */
export const findVisibleTerminalTab = (
	tabs: TerminalTabLike[],
	sessionId: string
): TerminalTabLike | undefined =>
	tabs.find((tab) => tab.kind === 'terminal' && tab.sessionId === sessionId);
