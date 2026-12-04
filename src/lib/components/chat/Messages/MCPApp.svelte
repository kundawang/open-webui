<script context="module" lang="ts">
	import type { CallToolResult } from '@modelcontextprotocol/client';

	export type MCPAppEmbed = {
		type: 'mcp_app';
		instance_id?: string;
		server_id: string;
		tool_name: string;
		binding: string;
		arguments: Record<string, unknown>;
		result: CallToolResult;
	};

	export type AppTrustGrant = {
		id: string;
		kind: string;
		tool_name: string;
		ttl_seconds: number;
		created_at: number;
		expires_at: number;
		revoked_at: number | null;
	};

	type AppDecision = {
		decision: 'allow' | 'confirm';
		reason: string;
		grant_id?: string | null;
		readonly: boolean;
		readonly_source: string | null;
		trust_available: boolean;
		ttl_options: number[];
	};

	export class AppRpcError extends Error {
		status: number;
		detail: unknown;
		constructor(message: string, status: number, detail: unknown) {
			super(message);
			this.name = 'AppRpcError';
			this.status = status;
			this.detail = detail;
		}
	}

	// The AppBridge callbacks consume heterogeneous JSON-RPC payloads; the
	// original helper returned response.json() (implicit any). One named alias
	// keeps those handler signatures assignable without scattering `any`.
	// eslint-disable-next-line @typescript-eslint/no-explicit-any
	type JsonRpcResult = any;
</script>

<script lang="ts">
	import { getContext, onDestroy, onMount } from 'svelte';
	import { get } from 'svelte/store';
	import { AppBridge, PostMessageTransport } from '@modelcontextprotocol/ext-apps/app-bridge';
	import { WEBUI_API_BASE_URL, WEBUI_VERSION } from '$lib/constants';
	import ConfirmDialog from '$lib/components/common/ConfirmDialog.svelte';
	import MCPAppTrustDialog from './MCPAppTrustDialog.svelte';
	import Spinner from '$lib/components/common/Spinner.svelte';
	import { injectCsp } from '$lib/utils/csp';
	import { getChatContext } from '$lib/components/chat/context';

	export let app: MCPAppEmbed;
	const i18n = getContext<typeof import('$lib/i18n').default>('i18n');
	const chatContext = getChatContext();
	const { submitPrompt } = chatContext;
	const lifetime = new AbortController();
	let iframe: HTMLIFrameElement;
	let bridge: AppBridge | undefined;
	let initialized = false;
	let closing = false;
	let status = '';
	let link = '';
	let observer: ResizeObserver | undefined;
	let loadTimeout: ReturnType<typeof setTimeout>;

	// --- Legacy single-confirm dialog (used by "send prompt from embed") ------
	let showConfirmation = false;
	let confirmationTitle = '';
	let confirmationText = '';
	let confirmCall: ((accept: boolean) => void) | undefined;

	// --- Restricted repeated-call trust gate ---------------------------------
	let showTrustDialog = false;
	let trustBusy = false;
	let trustDialogResolver: ((approved: boolean, approvalId?: string) => void) | undefined;
	let trustAbort: AbortSignal | undefined;
	let trustAbortHandler: (() => void) | undefined;
	let pendingCallKey = '';
	let dialogArgsText = '';
	let dialogToolName = '';
	let decision: AppDecision = {
		decision: 'confirm',
		reason: 'no_grant',
		readonly: false,
		readonly_source: null,
		trust_available: false,
		ttl_options: [300, 600, 900, 1800]
	};
	let grants: AppTrustGrant[] = [];
	let revokingGrantId = '';
	let nowTick = Date.now();
	let tickInterval: ReturnType<typeof setInterval> | undefined;

	const apiBase = `${WEBUI_API_BASE_URL}/tools/id/${encodeURIComponent(`server:mcp:${app.server_id}`)}/mcp/app`;

	function scope() {
		return {
			chat_id: (get(chatContext.chatId) as string) || '',
			instance_id: app.instance_id || app.binding
		};
	}

	async function apiPost<T = unknown>(
		path: string,
		body: Record<string, unknown>,
		signal?: AbortSignal
	): Promise<T> {
		const response = await fetch(`${apiBase}${path}`, {
			method: 'POST',
			headers: {
				'Content-Type': 'application/json',
				Authorization: `Bearer ${localStorage.token}`
			},
			body: JSON.stringify(body),
			signal: AbortSignal.any([
				lifetime.signal,
				AbortSignal.timeout(60000),
				...(signal ? [signal] : [])
			])
		});
		const data = await response.json().catch(() => null);
		if (!response.ok) {
			const detail = data?.detail;
			const message =
				typeof detail === 'string'
					? detail
					: typeof detail?.message === 'string'
						? detail.message
						: `App request failed (${response.status})`;
			throw new AppRpcError(message, response.status, detail);
		}
		return data as T;
	}

	async function rpc(
		method: string,
		params: object,
		signal?: AbortSignal,
		extra: Record<string, unknown> = {}
	): Promise<JsonRpcResult> {
		if (closing) throw new Error('App closed');
		return apiPost(
			'rpc',
			{ tool_name: app.tool_name, binding: app.binding, method, params, ...extra },
			signal
		);
	}

	function isConfirmationRequired(error: unknown): boolean {
		return (
			error instanceof AppRpcError &&
			(error.detail as { code?: string } | null)?.code === 'app_confirmation_required'
		);
	}

	function requestConfirmation(title: string, text: string, signal: AbortSignal): Promise<boolean> {
		return new Promise((resolve) => {
			if (confirmCall || closing || signal.aborted) return resolve(false);
			const abort = () => finish(false);
			const finish = (accept: boolean) => {
				signal.removeEventListener('abort', abort);
				showConfirmation = false;
				confirmCall = undefined;
				resolve(accept);
			};
			signal.addEventListener('abort', abort, { once: true });
			confirmationTitle = title;
			confirmationText = text;
			confirmCall = finish;
			showConfirmation = true;
		});
	}

	async function refreshGrants(): Promise<void> {
		try {
			const { chat_id, instance_id } = scope();
			const response = await fetch(
				`${apiBase}/trust?chat_id=${encodeURIComponent(chat_id)}&instance_id=${encodeURIComponent(instance_id)}`,
				{ headers: { Authorization: `Bearer ${localStorage.token}` }, signal: lifetime.signal }
			);
			if (!response.ok) return;
			const data = await response.json();
			grants = Array.isArray(data?.grants) ? (data.grants as AppTrustGrant[]) : [];
		} catch {
			// The revoke bar is best-effort; the server remains the enforcer.
		}
	}

	function closeTrustDialog(approved: boolean, approvalId?: string) {
		if (trustAbort && trustAbortHandler) trustAbort.removeEventListener('abort', trustAbortHandler);
		trustAbortHandler = undefined;
		showTrustDialog = false;
		trustBusy = false;
		trustAbort = undefined;
		const resolver = trustDialogResolver;
		trustDialogResolver = undefined;
		resolver?.(approved, approvalId);
	}

	function onTrustCancel() {
		closeTrustDialog(false);
	}

	async function onTrustAllowOnce() {
		if (trustBusy || !pendingCallKey) return;
		trustBusy = true;
		try {
			const { chat_id, instance_id } = scope();
			const [callName, argsRaw] = pendingCallKey.split('\u0000');
			const args = JSON.parse(argsRaw) as Record<string, unknown>;
			const result = await apiPost<{ approval_id: string }>(
				'/confirm',
				{
					tool_name: app.tool_name,
					binding: app.binding,
					chat_id,
					instance_id,
					call_name: callName,
					arguments: args
				},
				trustAbort
			);
			closeTrustDialog(true, result.approval_id);
		} catch (error) {
			trustBusy = false;
			status = error instanceof Error ? error.message : 'Confirmation failed';
		}
	}

	async function onTrustGrant(event: CustomEvent<{ ttl: number }>) {
		if (trustBusy || !pendingCallKey) return;
		trustBusy = true;
		try {
			const { chat_id, instance_id } = scope();
			const [callName, argsRaw] = pendingCallKey.split('\u0000');
			const args = JSON.parse(argsRaw) as Record<string, unknown>;
			await apiPost(
				'/trust',
				{
					tool_name: app.tool_name,
					binding: app.binding,
					chat_id,
					instance_id,
					call_name: callName,
					arguments: args,
					ttl_seconds: event.detail.ttl
				},
				trustAbort
			);
			await refreshGrants();
			closeTrustDialog(true);
		} catch (error) {
			trustBusy = false;
			// A refused grant (e.g. tool not server-verified read-only) falls back
			// to the plain once-only path instead of trapping the user.
			if (error instanceof AppRpcError && error.status === 409) {
				decision = {
					...decision,
					trust_available: false,
					readonly: false,
					reason: 'tool_not_readonly'
				};
			} else {
				status = error instanceof Error ? error.message : 'Trust request failed';
			}
		}
	}

	async function revokeGrant(grantId: string) {
		revokingGrantId = grantId;
		try {
			const response = await fetch(`${apiBase}/trust/${encodeURIComponent(grantId)}`, {
				method: 'DELETE',
				headers: { Authorization: `Bearer ${localStorage.token}` },
				signal: lifetime.signal
			});
			if (!response.ok) throw new Error('Revoke failed');
			await refreshGrants();
		} catch (error) {
			status = error instanceof Error ? error.message : 'Revoke failed';
		} finally {
			revokingGrantId = '';
		}
	}

	function grantRemainingSeconds(grant: AppTrustGrant): number {
		return Math.max(0, Math.floor(grant.expires_at * 1000 - nowTick) / 1000);
	}

	function formatRemaining(seconds: number): string {
		const s = Math.ceil(seconds);
		const m = Math.floor(s / 60);
		return m > 0 ? `${m}:${String(s % 60).padStart(2, '0')}` : `${s}s`;
	}

	/**
	 * Server-validated gate for an App tool call. Returns approval metadata
	 * (a one-time approval id for "Allow once") or `{ approved: false }` when the
	 * user cancelled. The server repeats the full check inside the RPC endpoint.
	 */
	async function ensureToolApproval(
		name: string,
		args: Record<string, unknown>,
		signal: AbortSignal
	): Promise<{ approved: boolean; approvalId?: string }> {
		if (closing || signal.aborted) return { approved: false };
		const { chat_id, instance_id } = scope();
		const auth = await apiPost<AppDecision>(
			'/authorize',
			{
				tool_name: app.tool_name,
				binding: app.binding,
				chat_id,
				instance_id,
				call_name: name,
				arguments: args
			},
			signal
		);
		if (auth.decision === 'allow') return { approved: true };

		// Confirmation required: show Open WebUI's own dialog. MCP metadata can
		// never grant trust by itself; only the server classification + this click.
		decision = auth;
		dialogToolName = name;
		dialogArgsText = JSON.stringify(args ?? {}, null, 2);
		pendingCallKey = `${name}\u0000${JSON.stringify(args ?? {})}`;
		trustAbort = signal;
		showTrustDialog = true;

		return await new Promise<{ approved: boolean; approvalId?: string }>((resolve) => {
			trustDialogResolver = (approved, approvalId) => resolve({ approved, approvalId });
			trustAbortHandler = () => closeTrustDialog(false);
			signal.addEventListener('abort', trustAbortHandler, { once: true });
		});
	}

	async function start() {
		const resource = await rpc('ui/resource', {});
		if (closing) return;
		bridge = new AppBridge(
			null,
			{ name: 'Open WebUI', version: WEBUI_VERSION },
			{
				openLinks: {},
				message: { text: {} },
				serverTools: {},
				serverResources: {},
				sandbox: { csp: resource.ui.csp ?? {} }
			},
			{
				hostContext: {
					theme: document.documentElement.classList.contains('dark') ? 'dark' : 'light',
					platform: 'web',
					displayMode: 'inline',
					availableDisplayModes: ['inline'],
					locale: navigator.language,
					timeZone: Intl.DateTimeFormat().resolvedOptions().timeZone,
					toolInfo: { tool: resource.tool },
					containerDimensions: { width: iframe.clientWidth, maxHeight: 10000 }
				}
			}
		);
		bridge.oncalltool = async ({ name, arguments: args }, extra) => {
			const signal = AbortSignal.any([
				lifetime.signal,
				extra.mcpReq.signal,
				AbortSignal.timeout(120000)
			]);
			const callArgs = (args ?? {}) as Record<string, unknown>;
			const approval = await ensureToolApproval(name, callArgs, signal);
			if (!approval.approved) throw new Error('Tool call cancelled');
			const scopeExtra = {
				...scope(),
				...(approval.approvalId ? { approval_id: approval.approvalId } : {})
			};
			try {
				return await rpc('tools/call', { name, arguments: callArgs }, signal, scopeExtra);
			} catch (error) {
				// Race-safe fallback: a grant may have expired or been revoked between
				// the authorize check and execution; the server's 409 asks us to ask.
				if (isConfirmationRequired(error)) {
					const retry = await ensureToolApproval(name, callArgs, signal);
					if (!retry.approved) throw new Error('Tool call cancelled');
					return rpc('tools/call', { name, arguments: callArgs }, signal, {
						...scope(),
						...(retry.approvalId ? { approval_id: retry.approvalId } : {})
					});
				}
				throw error;
			}
		};
		bridge.onreadresource = (params, extra) =>
			rpc('resources/read', { uri: params.uri }, extra.mcpReq.signal);
		bridge.onlistresources = (params, extra) =>
			rpc('resources/list', params?.cursor ? { cursor: params.cursor } : {}, extra.mcpReq.signal);
		bridge.onmessage = async ({ content }, extra) => {
			const text = content
				.flatMap((block) => (block.type === 'text' ? [block.text] : []))
				.join('\n\n');
			const signal = AbortSignal.any([lifetime.signal, extra.mcpReq.signal]);
			if (
				!text ||
				!submitPrompt ||
				!(await requestConfirmation($i18n.t('Confirm Prompt from Embed'), text, signal))
			)
				throw new Error('Message cancelled');
			submitPrompt(text);
			return {};
		};
		bridge.onopenlink = async ({ url }) => {
			const parsed = new URL(url);
			if (!['http:', 'https:'].includes(parsed.protocol) || parsed.username || parsed.password)
				throw new Error('Invalid link');
			link = parsed.href;
			window.open(link, '_blank', 'noopener,noreferrer');
			return {};
		};
		bridge.onrequestdisplaymode = async () => ({ mode: 'inline' });
		bridge.onsizechange = ({ height }) => {
			if (height !== undefined && Number.isFinite(height))
				iframe.style.height = `${Math.max(100, Math.min(10000, height))}px`;
		};
		bridge.oninitialized = () => {
			initialized = true;
			clearTimeout(loadTimeout);
			status = '';
			void bridge!.sendToolInput({ arguments: app.arguments });
			void bridge!.sendToolResult(app.result);
			void refreshGrants();
			tickInterval = setInterval(() => {
				nowTick = Date.now();
			}, 1000);
		};
		bridge.onerror = () => {
			status = 'App communication failed';
		};
		observer = new ResizeObserver(() => {
			if (initialized)
				bridge?.sendHostContextChange({
					containerDimensions: { width: iframe.clientWidth, maxHeight: 10000 }
				});
		});
		observer.observe(iframe);
		await bridge.connect(new PostMessageTransport(iframe.contentWindow!, iframe.contentWindow!));
		if (closing) {
			await bridge.close();
			return;
		}
		// shortcut: apps needing browser storage require a separate origin; keep srcdoc opaque.
		iframe.srcdoc =
			injectCsp('', resource.csp) +
			injectCsp('', resource.additional_csp) +
			'<style>*{scrollbar-width:none}::-webkit-scrollbar{display:none}</style>' +
			resource.html;
	}

	function stop() {
		if (closing) return;
		closing = true;
		clearTimeout(loadTimeout);
		if (tickInterval) clearInterval(tickInterval);
		observer?.disconnect();
		confirmCall?.(false);
		if (trustDialogResolver) closeTrustDialog(false);
		lifetime.abort();
		if (initialized) {
			void bridge
				?.teardownResource({}, { timeout: 1000 })
				.catch(() => {})
				.finally(() => bridge?.close());
		} else {
			void bridge?.close();
		}
	}

	// Keep the frame mounted briefly so the app can acknowledge teardown before removal.
	function teardown(node: HTMLElement) {
		node.inert = true;
		stop();
		return { duration: initialized ? 1100 : 0 };
	}

	onMount(() => {
		loadTimeout = setTimeout(() => {
			status = 'App did not initialize';
			stop();
		}, 30000);
		void start().catch((error) => {
			if (!closing) {
				status = error.message;
				stop();
			}
		});
	});
	onDestroy(stop);
</script>

<div class="relative" out:teardown|global>
	{#if status}
		<p role="status" class="text-sm text-gray-500">{$i18n.t(status)}</p>
	{:else if !initialized && !closing}
		<div
			class="absolute inset-0 grid place-items-center pointer-events-none"
			role="status"
			aria-label={$i18n.t('Loading')}
		>
			<Spinner />
		</div>
	{/if}
	<iframe
		bind:this={iframe}
		title={app.tool_name}
		class="block w-full border-0 rounded-xl"
		style="height:300px"
		sandbox="allow-scripts allow-downloads allow-popups"
		referrerpolicy="no-referrer"
	></iframe>
	{#if link}<a href={link} target="_blank" rel="noopener noreferrer" class="text-sm underline"
			>{$i18n.t('Open link')}</a
		>{/if}

	{#if grants.length > 0}
		<div class="mt-2 flex flex-wrap items-center gap-1.5">
			{#each grants as grant (grant.id)}
				<span
					class="inline-flex items-center gap-1.5 rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-1 text-[11px] text-emerald-800 dark:border-emerald-900/60 dark:bg-emerald-950/30 dark:text-emerald-300"
				>
					<svg
						xmlns="http://www.w3.org/2000/svg"
						viewBox="0 0 20 20"
						fill="currentColor"
						class="w-3 h-3"
						aria-hidden="true"
					>
						<path
							fill-rule="evenodd"
							d="M16.704 5.29a1 1 0 0 1 0 1.42l-7.5 7.5a1 1 0 0 1-1.42 0l-3.5-3.5a1 1 0 1 1 1.42-1.42l2.79 2.79 6.79-6.79a1 1 0 0 1 1.42 0Z"
							clip-rule="evenodd"
						/>
					</svg>
					<span class="max-w-[12rem] truncate">{grant.tool_name}</span>
					<span class="tabular-nums opacity-70"
						>{formatRemaining(grantRemainingSeconds(grant))}</span
					>
					<button
						type="button"
						class="ml-0.5 rounded-full px-1 text-emerald-700 hover:bg-emerald-100 dark:text-emerald-300 dark:hover:bg-emerald-900/50 disabled:opacity-50"
						disabled={revokingGrantId === grant.id}
						title={$i18n.t('Revoke trusted tool')}
						aria-label={$i18n.t('Revoke trust for {{tool}}', { tool: grant.tool_name })}
						on:click={() => revokeGrant(grant.id)}
					>
						<svg
							xmlns="http://www.w3.org/2000/svg"
							viewBox="0 0 20 20"
							fill="currentColor"
							class="w-3.5 h-3.5"
							aria-hidden="true"
						>
							<path
								d="M6.28 5.22a.75.75 0 0 0-1.06 1.06L8.06 8.12l-2.84 2.84a.75.75 0 1 0 1.06 1.06l2.84-2.84 2.84 2.84a.75.75 0 1 0 1.06-1.06l-2.84-2.84 2.84-2.84a.75.75 0 0 0-1.06-1.06L9.12 7.06 6.28 5.22Z"
							/>
						</svg>
					</button>
				</span>
			{/each}
			<span class="text-[11px] text-gray-400 dark:text-gray-500"
				>{$i18n.t('Trusted only for this App instance; server re-checks every call.')}</span
			>
		</div>
	{/if}
</div>

{#if showConfirmation}
	<ConfirmDialog
		bind:show={showConfirmation}
		title={confirmationTitle}
		on:confirm={() => confirmCall?.(true)}
		on:cancel={() => confirmCall?.(false)}
	>
		<pre class="whitespace-pre-wrap break-words text-sm">{confirmationText}</pre>
	</ConfirmDialog>
{/if}

<MCPAppTrustDialog
	bind:show={showTrustDialog}
	serverId={app.server_id}
	toolName={dialogToolName}
	argumentsText={dialogArgsText}
	readonly={decision.readonly}
	trustAvailable={decision.trust_available}
	readonlySource={decision.readonly_source}
	reason={decision.reason}
	ttlOptions={decision.ttl_options}
	busy={trustBusy}
	on:allowOnce={onTrustAllowOnce}
	on:trust={onTrustGrant}
	on:cancel={onTrustCancel}
/>
