<script lang="ts">
	import { getContext } from 'svelte';
	import { toast } from 'svelte-sonner';
	import Sparkles from '$lib/components/icons/Sparkles.svelte';
	import Refresh from '$lib/components/icons/Refresh.svelte';
	import Spinner from '$lib/components/common/Spinner.svelte';
	import {
		previewModelSuggestions,
		confirmModelSuggestions,
		type ModelSuggestionPreview,
		type ModelSuggestionConfirmResult,
		type PromptSuggestionItem
	} from '$lib/apis/models';

	const i18n = getContext<any>('i18n');

	/**
	 * Optional AI-assisted opening-question preview for the model editor.
	 *
	 * The preview is never written by this component: the author must tick
	 * suggestions and press "Add selected". In edit mode the choice is
	 * persisted through the revision-checked /suggestions/confirm endpoint
	 * (and the parent syncs its form state); in create mode (no model id yet)
	 * the chosen items are appended locally into the prompt-suggestions list
	 * and are saved with the new assistant.
	 */
	export let modelId: string | null = null;
	export let systemPrompt = '';
	export let contextName = '';
	export let disabled = false;
	export let onLocalApply: (items: PromptSuggestionItem[]) => void = () => {};
	export let onServerApplied: (result: ModelSuggestionConfirmResult) => void = () => {};

	let generating = false;
	let applying = false;
	let preview: ModelSuggestionPreview | null = null;
	let checked: boolean[] = [];
	let errorMessage = '';
	let conflict = false;

	$: hasInstructions = (systemPrompt || '').trim().length > 0;
	$: selectedCount = checked.filter(Boolean).length;
	$: allChecked =
		!!preview && preview.suggestions.length > 0 && checked.length === preview.suggestions.length &&
		checked.every(Boolean);

	const normalizeTitle = (title: PromptSuggestionItem['title']): [string, string] => {
		if (Array.isArray(title)) {
			return [String(title[0] ?? ''), String(title[1] ?? '')];
		}
		if (typeof title === 'string') return [title, ''];
		return ['', ''];
	};

	const errorDetail = (err: unknown): { message: string; code?: string } => {
		const envelope = (err ?? {}) as Record<string, unknown>;
		const detail = envelope.detail ?? envelope.message ?? err;
		if (detail && typeof detail === 'object') {
			const info = detail as Record<string, unknown>;
			const code = typeof info.code === 'string' ? info.code : undefined;
			const message =
				(typeof info.message === 'string' && info.message) ||
				code ||
				$i18n.t('Something went wrong.');
			return { message, code };
		}
		return {
			message: typeof detail === 'string' ? detail : $i18n.t('Something went wrong.')
		};
	};

	const generate = async () => {
		if (disabled || generating) return;
		if (!hasInstructions) {
			toast.error($i18n.t('Write the system instructions before generating opening questions.'));
			return;
		}

		generating = true;
		errorMessage = '';
		conflict = false;
		try {
			const result = await previewModelSuggestions(localStorage.token, {
				id: modelId,
				system: systemPrompt,
				context: contextName ? { name: contextName } : undefined
			});
			preview = result;
			checked = result.suggestions.map(() => true);
		} catch (err) {
			const info = errorDetail(err);
			preview = null;
			checked = [];
			errorMessage = info.message;
			toast.error(info.message);
		} finally {
			generating = false;
		}
	};

	const toggleAll = () => {
		if (!preview) return;
		const next = !allChecked;
		checked = preview.suggestions.map(() => next);
	};

	const toggleOne = (index: number) => {
		checked[index] = !checked[index];
		checked = checked;
	};

	const discard = () => {
		preview = null;
		checked = [];
		errorMessage = '';
		conflict = false;
	};

	const applySelected = async () => {
		if (!preview || applying || conflict) return;
		const items: PromptSuggestionItem[] = preview.suggestions
			.filter((_, index) => checked[index])
			.map((suggestion) => ({
				content: suggestion.content,
				title: normalizeTitle(suggestion.title)
			}));

		if (items.length === 0) {
			toast.error($i18n.t('Select at least one opening question.'));
			return;
		}

		applying = true;
		errorMessage = '';
		try {
			if (modelId) {
				const result = await confirmModelSuggestions(localStorage.token, {
					id: modelId,
					preview_token: preview.preview_token,
					selected: items
				});
				onServerApplied(result);
				toast.success($i18n.t('Selected opening questions were added to the assistant.'));
			} else {
				onLocalApply(items);
				toast.success($i18n.t('Selected opening questions were added to the prompt list.'));
			}
			discard();
		} catch (err) {
			const info = errorDetail(err);
			errorMessage = info.message;
			if (info.code === 'version_conflict' || info.code === 'instruction_changed') {
				conflict = true;
			}
			toast.error(info.message);
		} finally {
			applying = false;
		}
	};
</script>

<div class="mt-2 px-1">
	{#if !preview}
		<button
			type="button"
			class="flex items-center gap-1.5 rounded-lg border border-dashed border-base-300 px-2.5 py-1.5 text-xs font-medium text-base-600 transition-colors hover:border-base-400 hover:text-base-900 disabled:cursor-not-allowed disabled:opacity-40 dark:border-base-700 dark:text-base-300 dark:hover:border-base-500 dark:hover:text-base-100"
			disabled={disabled || generating || !hasInstructions}
			aria-label={$i18n.t('Generate opening questions with AI')}
			on:click={generate}
			title={hasInstructions
				? $i18n.t('Suggest opening questions from the current system instructions using the configured task model.')
				: $i18n.t('Write the system instructions first.')}
		>
			{#if generating}
				<Spinner className="size-3.5" />
				<span>{$i18n.t('Generating opening questions…')}</span>
			{:else}
				<Sparkles className="size-3.5" />
				<span>{$i18n.t('Suggest opening questions with AI')}</span>
			{/if}
		</button>
	{/if}

	{#if errorMessage && !preview}
		<div
			role="alert"
			class="mt-2 flex items-start justify-between gap-2 rounded-lg border border-red-200 bg-red-50 px-2.5 py-2 text-xs text-red-700 dark:border-red-900/60 dark:bg-red-950/40 dark:text-red-300"
		>
			<span class="min-w-0 break-words">{errorMessage}</span>
			<button
				type="button"
				class="shrink-0 font-medium underline-offset-2 hover:underline disabled:opacity-40"
				disabled={generating || disabled}
				on:click={generate}
			>
				{$i18n.t('Retry')}
			</button>
		</div>
	{/if}

	{#if preview}
		<div
			class="mt-2 rounded-xl border border-base-200 bg-base-50/60 p-2.5 dark:border-base-700/70 dark:bg-base-850/60"
			aria-live="polite"
		>
			<div class="flex flex-wrap items-center gap-x-3 gap-y-1">
				<span class="flex items-center gap-1.5 text-xs font-semibold text-base-800 dark:text-base-100">
					<Sparkles className="size-3.5" />
					{$i18n.t('AI suggestion preview')}
				</span>
				<span class="text-[0.7rem] text-base-500 dark:text-base-400">
					{$i18n.t('Review and choose the questions to add. Nothing is saved until you confirm.')}
				</span>
				<button
					type="button"
					class="ml-auto flex items-center gap-1 text-[0.7rem] text-base-500 hover:text-base-800 disabled:opacity-40 dark:text-base-400 dark:hover:text-base-200"
					disabled={generating || applying || disabled}
					on:click={generate}
					title={$i18n.t('Generate a fresh preview')}
				>
					{#if generating}
						<Spinner className="size-3" />
					{:else}
						<Refresh className="size-3" />
					{/if}
					{$i18n.t('Regenerate')}
				</button>
			</div>

			{#if conflict}
				<div
					role="alert"
					class="mt-2 rounded-lg border border-amber-200 bg-amber-50 px-2 py-1.5 text-xs text-amber-800 dark:border-amber-900/60 dark:bg-amber-950/40 dark:text-amber-200"
				>
					{errorMessage ||
						$i18n.t(
							'The instructions were changed by another author or your access was revoked. Generate a new preview before applying.'
						)}
				</div>
			{:else if errorMessage}
				<div role="alert" class="mt-2 text-xs text-red-600 dark:text-red-400">{errorMessage}</div>
			{/if}

			<label class="mt-2 flex cursor-pointer items-center gap-2 px-1 text-[0.7rem] font-medium text-base-500 dark:text-base-400">
				<input
					type="checkbox"
					class="size-3.5 shrink-0 accent-current"
					checked={allChecked}
					disabled={conflict || applying || disabled}
					on:change={toggleAll}
				/>
				{$i18n.t('Select all')}
				<span class="text-base-400 dark:text-base-500">({selectedCount}/{preview.suggestions.length})</span>
			</label>

			<ul class="mt-1 space-y-0.5">
				{#each preview.suggestions as suggestion, index}
					<li>
						<label
							class="flex cursor-pointer items-start gap-2 rounded-lg px-1.5 py-1.5 hover:bg-base-100/80 dark:hover:bg-base-800/60 {conflict
								? 'opacity-60'
								: ''}"
						>
							<input
								type="checkbox"
								class="mt-0.5 size-3.5 shrink-0 accent-current"
								checked={checked[index] ?? false}
								disabled={conflict || applying || disabled}
								on:change={() => toggleOne(index)}
								aria-label={suggestion.content}
							/>
							<span class="min-w-0">
								{#if normalizeTitle(suggestion.title).some((part) => part.trim())}
									<span class="block truncate text-[0.7rem] font-medium text-base-500 dark:text-base-400">
										{normalizeTitle(suggestion.title)
											.filter((part) => part.trim())
											.join(' · ')}
									</span>
								{/if}
								<span class="block break-words text-[0.8125rem] leading-5 text-base-900 dark:text-base-100">
									{suggestion.content}
								</span>
							</span>
						</label>
					</li>
				{/each}
			</ul>

			<div class="mt-2 flex flex-wrap items-center justify-end gap-2 border-t border-base-200/70 pt-2 dark:border-base-700/60">
				<button
					type="button"
					class="rounded-lg px-3 py-1.5 text-xs font-medium text-base-500 hover:text-base-800 disabled:opacity-40 dark:text-base-400 dark:hover:text-base-200"
					disabled={applying || generating}
					on:click={discard}
				>
					{$i18n.t('Discard preview')}
				</button>
				<button
					type="button"
					class="flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white transition-colors hover:bg-emerald-700 disabled:cursor-not-allowed disabled:opacity-40"
					disabled={applying || generating || conflict || selectedCount === 0 || disabled}
					on:click={applySelected}
				>
					{#if applying}
						<Spinner className="size-3.5" />
						<span>{$i18n.t('Adding…')}</span>
					{:else}
						<span>
							{$i18n.t('Add selected')}{selectedCount > 0 ? ` (${selectedCount})` : ''}
						</span>
					{/if}
				</button>
			</div>
		</div>
	{/if}
</div>
