/**
 * Structured-output contract parsing/validation for title and follow-up
 * generation.
 *
 * Mirrors `backend/open_webui/utils/task_contract.py`: the backend requests a
 * JSON schema from connections that support it and always validates the
 * returned values by type, length and count. This module is the UI-side half
 * of the contract for the title flow that is parsed in the browser (manual
 * "generate title" and voice chats). Every parser returns only UI-safe values
 * (`string | null` / `string[]`) and never the raw JSON block.
 */

export const TITLE_MIN_LENGTH = 1;
export const TITLE_MAX_LENGTH = 100;

export const FOLLOW_UP_MIN_COUNT = 1;
export const FOLLOW_UP_MAX_COUNT = 5;
export const FOLLOW_UP_ITEM_MIN_LENGTH = 1;
export const FOLLOW_UP_ITEM_MAX_LENGTH = 400;

export const TITLE_JSON_SCHEMA: Record<string, unknown> = {
	type: 'object',
	properties: {
		title: {
			type: 'string',
			minLength: TITLE_MIN_LENGTH,
			maxLength: TITLE_MAX_LENGTH
		}
	},
	required: ['title'],
	additionalProperties: false
};

export const FOLLOW_UPS_JSON_SCHEMA: Record<string, unknown> = {
	type: 'object',
	properties: {
		follow_ups: {
			type: 'array',
			items: {
				type: 'string',
				minLength: FOLLOW_UP_ITEM_MIN_LENGTH,
				maxLength: FOLLOW_UP_ITEM_MAX_LENGTH
			},
			minItems: FOLLOW_UP_MIN_COUNT,
			maxItems: FOLLOW_UP_MAX_COUNT
		}
	},
	required: ['follow_ups'],
	additionalProperties: false
};

const WRAPPING_QUOTES: Array<[string, string]> = [
	['"', '"'],
	['“', '”'],
	["'", "'"],
	['‘', '’'],
	['「', '」']
];

/** Parse JSON, with the legacy single-quote/smart-quote repair as a last resort. */
function lenientJsonParse(text: string): unknown {
	try {
		return JSON.parse(text);
	} catch {
		try {
			return JSON.parse(text.replace(/['‘’`]/g, '"'));
		} catch {
			return null;
		}
	}
}

/**
 * Extract the first JSON object/array embedded in model output.
 *
 * Handles raw JSON, markdown fences and prose around the payload (the legacy
 * first-`{`/last-`}` slicing), plus single-quoted variants.
 */
export function extractJsonPayload(content: unknown): unknown {
	if (typeof content === 'object' && content !== null) {
		return content;
	}
	if (typeof content !== 'string') {
		return null;
	}

	const candidates: string[] = [];
	const braceStart = content.indexOf('{');
	const braceEnd = content.lastIndexOf('}');
	if (braceStart !== -1 && braceEnd > braceStart) {
		candidates.push(content.slice(braceStart, braceEnd + 1));
	}
	const bracketStart = content.indexOf('[');
	const bracketEnd = content.lastIndexOf(']');
	if (bracketStart !== -1 && bracketEnd > bracketStart) {
		candidates.push(content.slice(bracketStart, bracketEnd + 1));
	}

	for (const candidate of candidates) {
		const parsed = lenientJsonParse(candidate);
		if (typeof parsed === 'object' && parsed !== null) {
			return parsed;
		}
	}
	return null;
}

/** True when `value` is itself a parseable JSON object/array block. */
export function looksLikeJsonBlock(value: string): boolean {
	if (typeof value !== 'string') return false;
	const text = value.trim();
	if (text.length < 2 || (text[0] !== '{' && text[0] !== '[') || (text[text.length - 1] !== '}' && text[text.length - 1] !== ']')) {
		return false;
	}
	const parsed = lenientJsonParse(text);
	return typeof parsed === 'object' && parsed !== null;
}

function stripWrappingQuotes(title: string): string {
	for (const [opening, closing] of WRAPPING_QUOTES) {
		if (title.length >= 2 && title[0] === opening && title[title.length - 1] === closing) {
			return title.slice(1, -1).trim();
		}
	}
	return title;
}

/**
 * Validate and clean a single title value by type and length.
 * Returns the cleaned title or `null` for non-strings, empty/over-long values
 * and nested raw JSON blocks.
 */
export function normalizeTitle(value: unknown, maxLength: number = TITLE_MAX_LENGTH): string | null {
	if (typeof value !== 'string') return null;
	let title = value.replace(/\s+/g, ' ').trim();
	title = stripWrappingQuotes(title);
	if (title.length < TITLE_MIN_LENGTH || title.length > maxLength) return null;
	if (looksLikeJsonBlock(title)) return null;
	return title;
}

/** Parse a title generation response into a UI-safe title (or `null`). */
export function parseTitleOutput(content: unknown): string | null {
	const payload = extractJsonPayload(content);
	if (typeof payload !== 'object' || payload === null || Array.isArray(payload)) {
		return null;
	}
	return normalizeTitle((payload as Record<string, unknown>).title);
}

/**
 * Validate and clean a follow-up list by type, per-item length and count.
 * Non-string / blank / over-long / JSON-block items are dropped, duplicates
 * removed and the result capped at `maxCount`.
 */
export function normalizeFollowUps(value: unknown, maxCount: number = FOLLOW_UP_MAX_COUNT): string[] {
	if (!Array.isArray(value)) return [];

	const result: string[] = [];
	const seen = new Set<string>();
	for (const item of value) {
		if (typeof item !== 'string') continue;
		const suggestion = item.trim();
		if (suggestion.length < FOLLOW_UP_ITEM_MIN_LENGTH) continue;
		if (suggestion.length > FOLLOW_UP_ITEM_MAX_LENGTH) continue;
		if (looksLikeJsonBlock(suggestion)) continue;
		if (seen.has(suggestion)) continue;
		seen.add(suggestion);
		result.push(suggestion);
		if (result.length >= maxCount) break;
	}
	return result;
}

/** Parse a follow-up generation response into UI-ready suggestion strings. */
export function parseFollowUpsOutput(content: unknown, maxCount: number = FOLLOW_UP_MAX_COUNT): string[] {
	const payload = extractJsonPayload(content);
	let suggestions: unknown;
	if (Array.isArray(payload)) {
		suggestions = payload;
	} else if (typeof payload === 'object' && payload !== null) {
		suggestions = (payload as Record<string, unknown>).follow_ups;
	} else {
		return [];
	}
	return normalizeFollowUps(suggestions, maxCount);
}
