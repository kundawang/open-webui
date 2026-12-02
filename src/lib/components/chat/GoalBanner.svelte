<script lang="ts">
	import { getContext } from 'svelte';
	import type { GoalState } from '$lib/utils/goalMode';
	import Tooltip from '$lib/components/common/Tooltip.svelte';

	const i18n: any = getContext('i18n');

	export let goal: GoalState | null = null;
	export let interrupted = false;
	export let onStop = () => {};
	export let onResume = () => {};
	export let onDismiss = () => {};

	const STATUS_STYLES: Record<string, string> = {
		running: 'border-blue-500/40 bg-blue-500/10 text-blue-700 dark:text-blue-300',
		completed: 'border-green-500/40 bg-green-500/10 text-green-700 dark:text-green-300',
		step_budget: 'border-amber-500/40 bg-amber-500/10 text-amber-700 dark:text-amber-300',
		tool_budget: 'border-amber-500/40 bg-amber-500/10 text-amber-700 dark:text-amber-300',
		timeout: 'border-amber-500/40 bg-amber-500/10 text-amber-700 dark:text-amber-300',
		stopped: 'border-base-300 bg-base-100 text-base-600 dark:text-base-300',
		failed: 'border-red-500/40 bg-red-500/10 text-red-700 dark:text-red-300'
	};

	$: stepUsage = goal?.maxSteps ? Math.min(100, Math.round((goal.steps / goal.maxSteps) * 100)) : null;
	$: toolUsage = goal?.maxToolCalls
		? Math.min(100, Math.round((goal.toolCalls / goal.maxToolCalls) * 100))
		: null;
	$: statusLabel = goal ? i18n.t(`goal:${goal.status}`) : '';
	$: detailRows = goal
		? [
				{ label: i18n.t('Steps'), value: goal.maxSteps ? `${goal.steps}/${goal.maxSteps}` : `${goal.steps}` },
				{
					label: i18n.t('Tool calls'),
					value: goal.maxToolCalls ? `${goal.toolCalls}/${goal.maxToolCalls}` : `${goal.toolCalls}`
				}
			]
		: [];
</script>

{#if goal}
	<div
		class="goal-banner mx-2 mb-2 rounded-xl border px-3 py-2 text-sm shadow-sm {STATUS_STYLES[goal.status] ??
		STATUS_STYLES.running}"
		data-testid="goal-banner"
		data-goal-status={goal.status}
		role="status"
		aria-live="polite"
	>
		<div class="flex items-start gap-2">
			<div class="min-w-0 flex-1">
				<div class="flex flex-wrap items-center gap-x-2 gap-y-1">
					<span class="font-semibold">{$i18n.t('Goal')}</span>
					<span
						class="rounded-full border px-1.5 py-0.5 text-[0.6875rem] leading-none uppercase tracking-wide"
						style="border-color: color-mix(in srgb, currentColor 30%, transparent)"
						data-testid="goal-status-pill"
					>
						{statusLabel}{interrupted && goal.status === 'running' ? ` · ${i18n.t('paused')}` : ''}
					</span>
					{#if goal.status === 'running' && interrupted}
						<span class="text-xs opacity-80">{$i18n.t('Paused for your message')}</span>
					{/if}
				</div>
				<p class="mt-1 line-clamp-2 break-words opacity-90" data-testid="goal-objective">
					{goal.objective}
				</p>

				<div class="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs opacity-90">
					{#each detailRows as row}
						<span>{row.label}: <span class="font-medium">{row.value}</span></span>
					{/each}
				</div>

				{#if stepUsage !== null || toolUsage !== null}
					<div class="mt-2 flex flex-col gap-1">
						{#if stepUsage !== null}
							<div
								class="h-1 w-full overflow-hidden rounded-full"
								style="background: color-mix(in srgb, currentColor 15%, transparent)"
							>
								<div
									class="h-full rounded-full"
									style={`width: ${stepUsage}%; background: color-mix(in srgb, currentColor 60%, transparent)`}
								></div>
							</div>
						{/if}
						{#if toolUsage !== null}
							<div
								class="h-1 w-full overflow-hidden rounded-full"
								style="background: color-mix(in srgb, currentColor 15%, transparent)"
							>
								<div
									class="h-full rounded-full"
									style={`width: ${toolUsage}%; background: color-mix(in srgb, currentColor 40%, transparent)`}
								></div>
							</div>
						{/if}
					</div>
				{/if}

				{#if goal.reason}
					<p class="mt-1.5 text-xs break-words opacity-90" data-testid="goal-reason">
						<span class="font-medium">{$i18n.t('Reason')}:</span> {goal.reason}
					</p>
				{/if}
			</div>

			<div class="flex shrink-0 items-center gap-1">
				{#if goal.status === 'running'}
					{#if interrupted}
						<Tooltip content={i18n.t('Resume the goal after your message.')}>
							<button
								type="button"
								class="goal-action-button rounded-lg px-2 py-1 text-xs font-medium"
								on:click={onResume}
								data-testid="goal-resume-button"
							>
								{$i18n.t('Resume')}
							</button>
						</Tooltip>
					{/if}
					<Tooltip content={i18n.t('Stop the goal and keep its results.')}>
						<button
							type="button"
							class="goal-action-button rounded-lg px-2 py-1 text-xs font-medium"
							on:click={onStop}
							data-testid="goal-stop-button"
						>
							{$i18n.t('Stop')}
						</button>
					</Tooltip>
				{:else}
					<Tooltip content={i18n.t('Dismiss this goal summary.')}>
						<button
							type="button"
							class="goal-action-button rounded-lg px-2 py-1 text-xs font-medium"
							on:click={onDismiss}
							data-testid="goal-dismiss-button"
						>
							{$i18n.t('Dismiss')}
						</button>
					</Tooltip>
				{/if}
			</div>
		</div>
	</div>
{/if}

<style>
	.goal-action-button:hover {
		background: color-mix(in srgb, currentColor 10%, transparent);
	}
</style>
