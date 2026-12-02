import { WEBUI_API_BASE_URL } from '$lib/constants';

/**
 * Revocable read-only authorization for a specific MCP App + Connection.
 *
 * The backend enforces the grant on every tool call: the current tool must
 * still be advertised as read-only, its definition fingerprint must match the
 * snapshot taken at grant time, the arguments must not trip parameter-risk
 * rules, and the caller must own the session. Grants are scoped to exactly one
 * (user, app, connection) triple and never inherited.
 */

export type MCPConsentScope = {
	user_id: string;
	app_id: string;
	connection_id: string;
};

export type GrantedMCPTool = {
	name: string;
	fingerprint: string;
	classification: string;
	classification_source: string;
};

export type MCPConsentGrant = {
	id: string;
	scope: MCPConsentScope;
	mode: 'read_only';
	version: number;
	status: 'active' | 'revoked' | 'superseded';
	source: string;
	inventory_fingerprint: string;
	tools: Record<string, GrantedMCPTool>;
	tool_names: string[];
	created_at: number;
	updated_at: number;
	revoked_at?: number | null;
	revoke_reason?: string | null;
};

export type MCPConsentAuditEvent = {
	id: string;
	ts: number;
	event_type:
		| 'mcp_consent.granted'
		| 'mcp_consent.revoked'
		| 'mcp_consent.call_allowed'
		| 'mcp_consent.confirmation_required'
		| 'mcp_consent.call_denied'
		| 'mcp_consent.call_approved'
		| string;
	user_id: string;
	app_id: string;
	connection_id: string;
	session_id?: string | null;
	tool_name?: string | null;
	grant_id?: string | null;
	decision: 'allow' | 'confirm';
	reason: string;
	risk_codes: string[];
	tool_names: string[];
};

export type CreateMCPConsentOptions = {
	/** MCP connection id used in `server:mcp:<server_id>` tool ids. */
	server_id?: string;
	/** Optional explicit boundary ids; otherwise derived from the connection. */
	app_id?: string;
	connection_id?: string;
};

const authHeaders = (token: string) => ({
	Accept: 'application/json',
	'Content-Type': 'application/json',
	...(token ? { Authorization: `Bearer ${token}` } : {})
});

const request = async <T>(url: string, init?: RequestInit): Promise<T> => {
	const res = await fetch(url, init);
	if (!res.ok) {
		let detail = `Request failed (${res.status})`;
		try {
			const body = await res.json();
			detail = body?.detail ?? detail;
		} catch {
			// non-JSON error body
		}
		throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail));
	}
	return res.json() as Promise<T>;
};

export const getMCPConsents = async (
	token: string,
	filters: { app_id?: string; connection_id?: string } = {}
): Promise<MCPConsentGrant[]> => {
	const params = new URLSearchParams();
	if (filters.app_id) params.set('app_id', filters.app_id);
	if (filters.connection_id) params.set('connection_id', filters.connection_id);
	const query = params.toString() ? `?${params.toString()}` : '';
	const data = await request<{ grants: MCPConsentGrant[] }>(
		`${WEBUI_API_BASE_URL}/mcp/consents/${query}`,
		{ method: 'GET', headers: authHeaders(token) }
	);
	return data.grants ?? [];
};

export const createMCPConsent = async (
	token: string,
	options: CreateMCPConsentOptions
): Promise<MCPConsentGrant> => {
	const data = await request<{ status: boolean; grant: MCPConsentGrant }>(
		`${WEBUI_API_BASE_URL}/mcp/consents/`,
		{
			method: 'POST',
			headers: authHeaders(token),
			body: JSON.stringify(options)
		}
	);
	return data.grant;
};

export const revokeMCPConsent = async (token: string, grantId: string): Promise<void> => {
	await request<{ status: boolean }>(`${WEBUI_API_BASE_URL}/mcp/consents/${encodeURIComponent(grantId)}`, {
		method: 'DELETE',
		headers: authHeaders(token)
	});
};

export const revokeMCPConsentByScope = async (
	token: string,
	scope: { app_id: string; connection_id: string } | { grant_id: string }
): Promise<void> => {
	await request<{ status: boolean }>(`${WEBUI_API_BASE_URL}/mcp/consents/revoke`, {
		method: 'POST',
		headers: authHeaders(token),
		body: JSON.stringify(scope)
	});
};

export const getMCPConsentAudit = async (token: string, limit = 100): Promise<MCPConsentAuditEvent[]> => {
	const data = await request<{ events: MCPConsentAuditEvent[] }>(
		`${WEBUI_API_BASE_URL}/mcp/consents/audit?limit=${Math.min(Math.max(limit, 1), 500)}`,
		{ method: 'GET', headers: authHeaders(token) }
	);
	return data.events ?? [];
};
