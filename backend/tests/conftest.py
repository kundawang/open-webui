"""Shared test scaffolding for the embedding filter lifecycle.

The production module ``open_webui.utils.embedding_filters`` is fully
self-contained and imports the rest of Open WebUI lazily, so the tests can
exercise it with lightweight stand-ins instead of the whole application
dependency tree. These stubs mirror the real shapes the module depends on:

* ``process_filter_functions`` from ``open_webui.utils.filter``
* ``resolve_filter_pipeline`` / ``get_filter_context``
* ``log_model_usage`` from ``open_webui.utils.audit``
* ``ENABLE_FUNCTIONS`` from ``open_webui.env``
"""

from __future__ import annotations

import inspect
import sys
import types
from types import SimpleNamespace

import pytest


# ---------------------------------------------------------------------------
# Stub package tree
# ---------------------------------------------------------------------------

def _ensure_package(name: str) -> types.ModuleType:
    module = sys.modules.get(name)
    if module is None:
        module = types.ModuleType(name)
        module.__path__ = []  # mark as package
        sys.modules[name] = module
    return module


for _pkg in ('open_webui', 'open_webui.utils'):
    _ensure_package(_pkg)


class FakeHTTPException(Exception):
    def __init__(self, status_code: int, detail: str | None = None):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


_fastapi = _ensure_package('fastapi')
_fastapi.HTTPException = FakeHTTPException
_fastapi.Request = SimpleNamespace  # only used as a type annotation


# ---------------------------------------------------------------------------
# Filter pipeline stand-ins
# ---------------------------------------------------------------------------

class FilterRegistry:
    """Stands in for the DB-backed function registry.

    ``pipeline`` maps model id -> list of fake filter instances. Each instance
    may define ``inlet`` and/or ``outlet`` coroutines.
    """

    def __init__(self):
        self.pipeline: dict[str, list] = {}
        self.calls: list[tuple[str, str, str]] = []  # (filter_id, hook, user_id)


REGISTRY = FilterRegistry()


async def fake_resolve_filter_pipeline(request, model_info, enabled_filter_ids=None):
    model_id = model_info['id'] if isinstance(model_info, dict) else model_info
    filters = list(REGISTRY.pipeline.get(model_id, []))
    # Return (ids, functions) like the real resolve_filter_pipeline.
    return [getattr(f, 'filter_id', repr(f)) for f in filters], filters


class FakeFilterContext:
    def __init__(self):
        pass


def fake_get_filter_context(request):
    return FakeFilterContext()


async def fake_process_filter_functions(
    request,
    filter_context,
    filter_functions,
    filter_type,
    form_data,
    extra_params,
):
    """Mirrors open_webui.utils.filter.process_filter_functions' contract."""
    for function in filter_functions:
        handler = getattr(function, filter_type, None)
        if handler is None:
            continue

        sig = inspect.signature(handler)
        params = {'body': form_data}
        for name, value in extra_params.items():
            if name in sig.parameters:
                params[name] = value

        # Record before invoking so a rejecting filter still appears in the
        # ordering trace (the inlet ran, even though it raised).
        user = extra_params.get('__user__') or {}
        REGISTRY.calls.append(
            (
                getattr(function, 'filter_id', repr(function)),
                filter_type,
                user.get('id', 'none'),
            )
        )

        if inspect.iscoroutinefunction(handler):
            result = await handler(**params)
        else:
            result = handler(**params)

        if result is not None:
            form_data = result

    return form_data, {}


def fake_log_model_usage(request, user, model_id, usage, task=None):
    if not usage:
        return
    request.state.usage_records.append(
        {
            'user_id': user['id'] if isinstance(user, dict) else user.id,
            'model_id': model_id,
            'usage': dict(usage),
            'task': task,
        }
    )


_filter_module = _ensure_package('open_webui.utils.filter')
_filter_module.resolve_filter_pipeline = fake_resolve_filter_pipeline
_filter_module.get_filter_context = fake_get_filter_context
_filter_module.process_filter_functions = fake_process_filter_functions

_audit_module = _ensure_package('open_webui.utils.audit')
_audit_module.log_model_usage = fake_log_model_usage

_env_module = _ensure_package('open_webui.env')
_env_module.ENABLE_FUNCTIONS = True


def install_unit_test_stubs():
    """Re-assert this suite's stubs on the shared open_webui.* module names.

    The integration suite installs its own heavier stub tree under the same
    dotted names and may replace the module objects themselves. Because both
    run in one process, re-fetch whatever currently occupies each name (or
    recreate our package) and overwrite the relevant attributes, so the
    module-under-test's lazy imports resolve to these stand-ins.
    """
    import sys

    filter_mod = sys.modules.get('open_webui.utils.filter') or _ensure_package('open_webui.utils.filter')
    filter_mod.resolve_filter_pipeline = fake_resolve_filter_pipeline
    filter_mod.get_filter_context = fake_get_filter_context
    filter_mod.process_filter_functions = fake_process_filter_functions

    audit_mod = sys.modules.get('open_webui.utils.audit') or _ensure_package('open_webui.utils.audit')
    audit_mod.log_model_usage = fake_log_model_usage

    env_mod = sys.modules.get('open_webui.env') or _ensure_package('open_webui.env')
    env_mod.ENABLE_FUNCTIONS = True


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

class FakeUser:
    def __init__(self, user_id: str, charge_code: str | None = None):
        self.id = user_id
        self.name = user_id
        self.email = f'{user_id}@example.com'
        self.role = 'user'
        self.charge_code = charge_code

    def model_dump(self):
        return {
            'id': self.id,
            'name': self.name,
            'email': self.email,
            'role': self.role,
        }


def make_request(*, bypass_filter: bool = False, metadata: dict | None = None):
    state = SimpleNamespace(
        bypass_filter=bypass_filter,
        metadata=metadata if metadata is not None else {},
        usage_records=[],
    )
    return SimpleNamespace(state=state, method='POST', url='http://test/api/v1/embeddings')


class FakeProvider:
    """Stand-in OpenAI-compatible embedding provider.

    Counts exchanges so tests can assert one provider call per attempt, and
    supports scripted failures to exercise the retry/failure accounting rules.
    """

    def __init__(
        self,
        *,
        fail_times: int = 0,
        usage: dict | None = None,
        exc: Exception | None = None,
    ):
        self.calls: list[dict] = []
        self.fail_times = fail_times
        self.attempt = 0
        self.usage = usage if usage is not None else {'prompt_tokens': 7, 'total_tokens': 7}
        self.exc = exc or RuntimeError('provider 503')

    async def __call__(self, body: dict) -> dict:
        self.attempt += 1
        self.calls.append(dict(body))
        if self.attempt <= self.fail_times:
            raise self.exc

        input_items = body.get('input', [])
        if isinstance(input_items, str):
            input_items = [input_items]
        return {
            'object': 'list',
            'model': body.get('model'),
            'data': [
                {'object': 'embedding', 'index': i, 'embedding': [float(i), 0.1, 0.2]}
                for i in range(len(input_items))
            ],
            'usage': dict(self.usage),
        }


class BillingFilter:
    """Organization billing filter: allow-listed metadata + usage ledger.

    Per-user ledgers prove one user's charge code can never land on another
    user's entry. The inlet stamps a charge code into allow-listed metadata;
    the outlet records one usage entry with that code.
    """

    def __init__(self, filter_id: str, ledger: dict, default_code: str = 'ORG-DEFAULT'):
        self.filter_id = filter_id
        self.ledger = ledger
        self.default_code = default_code

    async def inlet(self, body: dict, __user__: dict | None = None):
        user_id = (__user__ or {}).get('id', 'unknown')
        # Reject requests without an allow-listed metadata bag by adding one
        # (filters may adjust allowed metadata), then stamp the charge code.
        metadata = dict(body.get('metadata') or {})
        metadata.setdefault('charge_code', f'{self.default_code}-{user_id}')
        body['metadata'] = metadata
        return body

    async def outlet(self, body: dict, __user__: dict | None = None):
        user_id = (__user__ or {}).get('id', 'unknown')
        # Reconcile against the request metadata the inlet actually sent.
        request_metadata = body.get('request', {}).get('metadata') or body.get('metadata') or {}
        charge_code = request_metadata.get('charge_code')
        self.ledger.setdefault(user_id, []).append(
            {
                'filter': self.filter_id,
                'usage': body.get('usage'),
                'charge_code': charge_code,
                'model': body.get('model'),
            }
        )
        return body


class RejectingFilter:
    """Inlet that denies the exchange outright."""

    def __init__(self, filter_id: str, status_code: int = 403):
        self.filter_id = filter_id
        self.status_code = status_code

    async def inlet(self, body: dict, __user__: dict | None = None):
        raise FakeHTTPException(self.status_code, 'embedding denied by organization policy')


class AdjustingFilter:
    """Inlet that rewrites allow-listed metadata and proves the provider sees it."""

    def __init__(self, filter_id: str):
        self.filter_id = filter_id

    async def inlet(self, body: dict, __user__: dict | None = None):
        metadata = dict(body.get('metadata') or {})
        metadata['cost_center'] = 'ai-platform'
        body['metadata'] = metadata
        return body


@pytest.fixture(autouse=True)
def reset_registry():
    REGISTRY.pipeline.clear()
    REGISTRY.calls.clear()
    yield
    REGISTRY.pipeline.clear()
    REGISTRY.calls.clear()


@pytest.fixture
def load_module():
    import importlib.util
    import pathlib

    # Defend against the integration suite's stub tree sharing these names.
    install_unit_test_stubs()

    module_path = (
        pathlib.Path(__file__).resolve().parents[1] / 'open_webui' / 'utils' / 'embedding_filters.py'
    )
    spec = importlib.util.spec_from_file_location('embedding_filters_under_test', module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODEL_INFO = {'id': 'text-embedding-3-small', 'info': {'meta': {}}}
