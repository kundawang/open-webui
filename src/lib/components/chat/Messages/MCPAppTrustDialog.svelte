<script lang="ts">
	import { getContext, onMount, onDestroy, createEventDispatcher } from 'svelte';
	import { fade } from 'svelte/transition';
	import { flyAndScale } from '$lib/utils/transitions';

	const i18n = getContext<typeof import('$lib/i18n').default>('i18n');
	const dispatch = createEventDispatcher<{
		allowOnce: void;
		trust: { ttl: number };
		cancel: void;
	}>();

	export let show = false;
	export let serverId = '';
	export let toolName = '';
	export let argumentsText = '';
	export let readonly = false;
	export let trustAvailable = false;
	export let readonlySource: string | null = null;
	export let reason = '';
	export let ttlOptions: number[] = [300, 600, 900, 1800];
	export let busy = false;

	let ttl = 600;
	let modalElement: HTMLElement | null = null;

	const ttlLabel = (seconds: number) => {
		if (seconds < 60) return `${seconds}s`;
		const minutes = Math.round(seconds / 60);
		return minutes === 1 ? $i18n.t('1 minute') : $i18n.t('{{count}} minutes', { count: minutes });
	};

	const reasonText = () => {
		switch (reason) {
			case 'args_changed':
				return $i18n.t(
					'The call parameters changed since the trusted call, so confirmation is required again.'
				);
			case 'tool_changed':
				return $i18n.t(
					'The tool definition changed on the server, so confirmation is required again.'
				);
			case 'expired':
				return $i18n.t('The short-lived trust expired.');
			case 'revoked':
				return $i18n.t('Trust was revoked.');
			case 'scope_mismatch':
				return $i18n.t(
					'This call comes from a different chat or App instance than the trusted one.'
				);
			case 'tool_not_readonly':
				return $i18n.t(
					'This tool is not on the server-verified read-only list, so it cannot be trusted for repeated calls.'
				);
			default:
				return $i18n.t('This App wants to call a tool. Review the exact call before allowing it.');
		}
	};

	function onKeydown(event: KeyboardEvent) {
		if (event.key === 'Escape' && show && !busy) dispatch('cancel');
	}

	onMount(() => window.addEventListener('keydown', onKeydown));
	onDestroy(() => window.removeEventListener('keydown', onKeydown));
</script>

{#if show}
	<div
		bind:this={modalElement}
		class="modal fixed top-0 right-0 left-0 bottom-0 bg-black/60 w-full h-screen max-h-[100dvh] flex justify-center z-99999999 overflow-hidden overscroll-contain"
		in:fade={{ duration: 10 }}
		role="presentation"
		on:mousedown={() => {
			if (!busy) dispatch('cancel');
		}}
	>
		<div
			role="dialog"
			aria-modal="true"
			aria-label={$i18n.t('Tool call confirmation')}
			tabindex="-1"
			class="m-auto max-w-full w-[34rem] mx-2 bg-white dark:bg-gray-950 rounded-3xl max-h-[100dvh] shadow-3xl border border-white dark:border-gray-900 overflow-y-auto"
			in:flyAndScale
			on:mousedown={(e) => e.stopPropagation()}
		>
			<div class="px-5 py-5 flex flex-col">
				<div class="flex items-center gap-2 text-sm font-medium dark:text-gray-200 mb-1">
					<span>{$i18n.t('Tool call')}</span>
					{#if readonly}
						<span
							class="inline-flex items-center gap-1 rounded-full bg-emerald-100 px-2 py-0.5 text-[11px] font-medium text-emerald-800 dark:bg-emerald-900/40 dark:text-emerald-300"
							title={readonlySource === 'connection_config'
								? $i18n.t('Read-only verified by the MCP connection configuration')
								: $i18n.t('Read-only verified by the server-side allowlist')}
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
							{$i18n.t('Verified read-only')}
						</span>
					{/if}
				</div>

				<p class="text-xs text-gray-500 dark:text-gray-400 mb-2">{reasonText()}</p>

				<div
					class="rounded-xl bg-gray-50 dark:bg-gray-900 border border-gray-200 dark:border-gray-800 px-3 py-2 mb-3"
				>
					<div class="text-[11px] uppercase tracking-wide text-gray-400 dark:text-gray-500 mb-1">
						{serverId}: {toolName}
					</div>
					<pre
						class="whitespace-pre-wrap break-words text-xs text-gray-700 dark:text-gray-300 max-h-48 overflow-auto m-0">{argumentsText}</pre>
				</div>

				{#if readonly && trustAvailable}
					<div
						class="rounded-xl border border-emerald-200 dark:border-emerald-900/60 bg-emerald-50/60 dark:bg-emerald-950/20 px-3 py-2.5 mb-3"
					>
						<label
							class="flex items-center justify-between gap-3 text-xs text-emerald-900 dark:text-emerald-200"
						>
							<span class="font-medium"
								>{$i18n.t('Trust this tool for repeated polls in this App only')}</span
							>
							<select
								bind:value={ttl}
								class="rounded-lg border border-emerald-300 dark:border-emerald-800 bg-white dark:bg-gray-900 px-2 py-1 text-xs text-gray-800 dark:text-gray-100 outline-hidden"
								disabled={busy}
								aria-label={$i18n.t('Trust duration')}
							>
								{#each ttlOptions as seconds (seconds)}
									<option value={seconds}>{ttlLabel(seconds)}</option>
								{/each}
							</select>
						</label>
						<p class="mt-1 text-[11px] text-emerald-800/80 dark:text-emerald-300/70">
							{$i18n.t(
								'Server re-checks the session, tool identity and exact parameters on every call. Parameter changes, write tools, another chat, expiry or revocation restore confirmation immediately.'
							)}
						</p>
					</div>
				{/if}

				<div class="mt-1 flex flex-col gap-1.5">
					{#if readonly && trustAvailable}
						<button
							type="button"
							class="flex h-9 w-full items-center justify-center gap-1.5 rounded-lg px-2.5 text-xs font-medium transition bg-emerald-700 text-white hover:bg-emerald-800 disabled:opacity-60"
							disabled={busy}
							on:click={() => dispatch('trust', { ttl: Number(ttl) })}
						>
							{$i18n.t('Trust for {{duration}} and run', { duration: ttlLabel(Number(ttl)) })}
						</button>
					{/if}
					<button
						type="button"
						class="flex h-9 w-full items-center justify-center gap-1.5 rounded-lg px-2.5 text-xs font-medium transition bg-gray-900 text-white hover:bg-black dark:bg-gray-100 dark:text-gray-900 dark:hover:bg-white disabled:opacity-60"
						disabled={busy}
						on:click={() => dispatch('allowOnce')}
					>
						{$i18n.t('Allow this call once')}
					</button>
					<button
						type="button"
						class="flex h-9 w-full items-center justify-center gap-1.5 rounded-lg px-2.5 text-xs font-normal transition bg-gray-100 hover:bg-gray-100/70 text-gray-800 dark:bg-gray-850 dark:hover:bg-gray-850/60 dark:text-white disabled:opacity-60"
						disabled={busy}
						on:click={() => dispatch('cancel')}
					>
						{$i18n.t('Cancel')}
					</button>
				</div>
			</div>
		</div>
	</div>
{/if}
