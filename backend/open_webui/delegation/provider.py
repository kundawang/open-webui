"""Server-side provider client for delegated inference.

This is the *only* component that talks to an underlying model provider and
the *only* place a funding key is decrypted.  Its request target is built
exclusively from the server-side pinned connection row and the assistant's
pinned model; runner-supplied values never reach it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx

from open_webui.delegation.crypto import open_secret
from open_webui.delegation.errors import PROVIDER_ERROR, PROVIDER_TIMEOUT, DelegationError
from open_webui.delegation.models import DelegationConnection

_DEFAULT_TIMEOUT = httpx.Timeout(connect=10.0, read=300.0, write=30.0, pool=10.0)


@dataclass
class ProviderResult:
    provider_request_id: str | None
    content: str
    finish_reason: str | None
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    raw_usage: dict[str, Any]


class DelegationProviderClient:
    """OpenAI-chat-completions-compatible client bound to one connection."""

    async def chat_completion(
        self,
        *,
        connection: DelegationConnection,
        model: str,
        messages: list[dict[str, str]],
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ProviderResult:
        # Decrypt the funding credential only for the outgoing call.
        try:
            api_key = open_secret(connection.api_key_encrypted)
        except ValueError as exc:
            raise DelegationError(
                'CONNECTION_CREDENTIAL_UNAVAILABLE',
                f'Cannot decrypt credential for connection {connection.id}: {exc}',
                503,
            ) from exc

        base = (connection.base_url or '').rstrip('/')
        url = f'{base}/chat/completions'

        wire_messages: list[dict[str, str]] = []
        if system_prompt:
            wire_messages.append({'role': 'system', 'content': system_prompt})
        wire_messages.extend(messages)

        # NOTE: model is the assistant-pinned model.  There is deliberately no
        # parameter allowing the caller to override model/base/key.
        payload: dict[str, Any] = {
            'model': model,
            'messages': wire_messages,
            'stream': False,
        }
        if temperature is not None:
            payload['temperature'] = temperature
        if max_tokens is not None:
            payload['max_tokens'] = max_tokens

        headers = {
            'Authorization': f'Bearer {api_key}',
            'Content-Type': 'application/json',
            'Accept': 'application/json',
        }

        try:
            async with httpx.AsyncClient(timeout=_DEFAULT_TIMEOUT) as client:
                response = await client.post(url, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise DelegationError(PROVIDER_TIMEOUT, f'Provider request timed out: {exc}', 504) from exc
        except httpx.HTTPError as exc:
            raise DelegationError(PROVIDER_ERROR, f'Provider connection error: {exc}', 502) from exc

        if response.status_code >= 400:
            detail = response.text[:1000]
            raise DelegationError(
                PROVIDER_ERROR,
                f'Provider {response.status_code} for connection {connection.id} model {model}: {detail}',
                502,
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise DelegationError(PROVIDER_ERROR, 'Provider returned a non-JSON response', 502) from exc

        try:
            choice = data['choices'][0]
            content = choice['message']['content'] or ''
            finish_reason = choice.get('finish_reason')
            usage = data.get('usage') or {}
            prompt_tokens = int(usage.get('prompt_tokens') or 0)
            completion_tokens = int(usage.get('completion_tokens') or 0)
            total_tokens = int(usage.get('total_tokens') or (prompt_tokens + completion_tokens))
            return ProviderResult(
                provider_request_id=data.get('id') or response.headers.get('x-request-id'),
                content=content,
                finish_reason=finish_reason,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                raw_usage=usage,
            )
        except (KeyError, IndexError, TypeError) as exc:
            raise DelegationError(
                PROVIDER_ERROR, f'Provider response missing expected fields: {data!r:.500}', 502
            ) from exc
