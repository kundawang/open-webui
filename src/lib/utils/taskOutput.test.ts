import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import {
	FOLLOW_UP_ITEM_MAX_LENGTH,
	FOLLOW_UP_MAX_COUNT,
	parseFollowUpsOutput,
	parseTitleOutput
} from './taskOutput';

const FIXTURE_DIR = fileURLToPath(new URL('../../../test/fixtures/task_contract/', import.meta.url));
const manifest = JSON.parse(readFileSync(`${FIXTURE_DIR}manifest.json`, 'utf-8')) as {
	cases: Array<{
		id: string;
		task: 'title' | 'follow_ups';
		class: 'compliant' | 'malformed' | 'unsupported';
		file: string;
		http_status: number;
		expect: Record<string, unknown>;
	}>;
};
const casesById = new Map(manifest.cases.map((c) => [c.id, c]));

interface RecordingMessage {
	content?: unknown;
}
interface RecordingBody {
	choices?: Array<{ message?: RecordingMessage }>;
}

const loadBody = (file: string): RecordingBody =>
	JSON.parse(readFileSync(`${FIXTURE_DIR}${file}`, 'utf-8')) as RecordingBody;
const messageContent = (body: RecordingBody): string => {
	const content = body.choices?.[0]?.message?.content;
	return typeof content === 'string' ? content : '';
};

describe('task output contract — recorded responses', () => {
	it.each([
		'title-compliant-json',
		'title-compliant-structured',
		'title-malformed-prose-fence',
		'title-malformed-single-quotes',
		'title-malformed-wrong-type',
		'title-malformed-nested-json-block',
		'title-malformed-too-long',
		'title-unsupported-plain-prose',
		'title-text-fallback-after-retry'
	])('derives the UI-usable title for %s', (caseId) => {
		const testCase = casesById.get(caseId)!;
		const title = parseTitleOutput(messageContent(loadBody(testCase.file)));
		expect(title).toBe(testCase.expect.title ?? null);
		if (testCase.expect.must_not_render_raw_json) {
			expect(title).toBeNull();
		}
	});

	it('never returns a raw JSON block as the title (regression)', () => {
		const testCase = casesById.get('title-malformed-nested-json-block')!;
		const content = messageContent(loadBody(testCase.file));
		expect(parseTitleOutput(content)).toBeNull();
	});

	it.each([
		'followups-compliant-json',
		'followups-compliant-structured',
		'followups-malformed-prose-around-json',
		'followups-malformed-mixed-items',
		'followups-malformed-count-and-length',
		'followups-unsupported-prose-only',
		'followups-text-fallback-after-retry'
	])('derives UI-ready suggestions for %s', (caseId) => {
		const testCase = casesById.get(caseId)!;
		const followUps = parseFollowUpsOutput(messageContent(loadBody(testCase.file)));
		expect(followUps).toEqual(testCase.expect.follow_ups ?? []);
		expect(followUps.length).toBeLessThanOrEqual(FOLLOW_UP_MAX_COUNT);
		for (const item of followUps) {
			expect(typeof item).toBe('string');
			expect(item.length).toBeLessThanOrEqual(FOLLOW_UP_ITEM_MAX_LENGTH);
		}
		expect(new Set(followUps).size).toBe(followUps.length);
	});

	it('salvages valid items from a mixed malformed envelope', () => {
		const testCase = casesById.get('followups-malformed-mixed-items')!;
		expect(parseFollowUpsOutput(messageContent(loadBody(testCase.file)))).toEqual([
			'Valid suggestion one',
			'Valid suggestion two'
		]);
	});

	it('applies count and length bounds on the count/length recording', () => {
		const testCase = casesById.get('followups-malformed-count-and-length')!;
		const result = parseFollowUpsOutput(messageContent(loadBody(testCase.file)));
		expect(result).toEqual([
			'Short valid suggestion A',
			'Short valid suggestion B',
			'duplicate me',
			'Item three',
			'Item four'
		]);
	});

	it('returns empty suggestions for prose-only unsupported output', () => {
		const testCase = casesById.get('followups-unsupported-prose-only')!;
		expect(parseFollowUpsOutput(messageContent(loadBody(testCase.file)))).toEqual([]);
	});
});

describe('task output contract — parser edge cases', () => {
	it('validates title types and bounds', () => {
		expect(parseTitleOutput('{"title":"  Spaced Title  "}')).toBe('Spaced Title');
		expect(parseTitleOutput('{"title":"Line\\nBreak"}')).toBe('Line Break');
		expect(parseTitleOutput('{"title":123}')).toBeNull();
		expect(parseTitleOutput('{"title":true}')).toBeNull();
		expect(parseTitleOutput('{"title":null}')).toBeNull();
		expect(parseTitleOutput('{"title":"' + 'x'.repeat(101) + '"}')).toBeNull();
		expect(parseTitleOutput('not json')).toBeNull();
		expect(parseTitleOutput({ title: 'already an object' })).toBe('already an object');
	});

	it('tolerates prose and markdown fences around JSON', () => {
		const response = 'Here you go:\n```json\n{"title":"Fenced Title"}\n```\n';
		expect(parseTitleOutput(response)).toBe('Fenced Title');
		expect(parseFollowUpsOutput('prefix {"follow_ups":["a","b"]} suffix')).toEqual(['a', 'b']);
	});

	it('accepts a bare follow-up array and filters invalid entries', () => {
		expect(parseFollowUpsOutput('["q1", 2, "q2"]')).toEqual(['q1', 'q2']);
		expect(parseFollowUpsOutput('{"follow_ups":"not-a-list"}')).toEqual([]);
	});
});
