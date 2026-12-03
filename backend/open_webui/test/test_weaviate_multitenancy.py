"""
Tests for the multi-tenant Weaviate vector backend
(open_webui.retrieval.vector.dbs.weaviate_multitenancy).

These tests run against a fake in-memory Weaviate client — no Weaviate
server and no third-party packages beyond pydantic/pytest are required.
They verify that two tenants holding documents with the same id/text stay
isolated for create/write/query/delete, that tenant identifiers are
validated, that "tenant does not exist" is distinguished from "service
unavailable" (no cross-tenant fallback on errors), and that the legacy
single-tenant path is untouched when the option is off.
"""

import importlib.util
import math
import sys
import types
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Fake weaviate module
# ---------------------------------------------------------------------------


class FakeTenantNotFoundError(Exception):
    """Mimics Weaviate's 'tenant not found' error (REST and gRPC flavours)."""


class FakeServiceUnavailableError(Exception):
    """Mimics a transient Weaviate outage (connection/transport failure)."""


class FakeTenantConflictError(Exception):
    """Mimics Weaviate's 409 when creating a tenant that already exists."""


class _FakeFilter:
    def __init__(self, fn):
        self._fn = fn

    def evaluate(self, properties):
        return self._fn(properties)


class _FakeByProperty:
    def __init__(self, name):
        self._name = name

    def equal(self, value):
        name = self._name
        return _FakeFilter(lambda props: props.get(name) == value)


class _FakeFilterFactory:
    @staticmethod
    def by_property(name):
        return _FakeByProperty(name)

    @staticmethod
    def any_of(filters):
        return _FakeFilter(lambda props: any(f.evaluate(props) for f in filters))

    @staticmethod
    def all_of(filters):
        return _FakeFilter(lambda props: all(f.evaluate(props) for f in filters))


def _cosine_distance(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 2.0
    return 1.0 - dot / (norm_a * norm_b)


class _FakeBatchContext:
    def __init__(self, collection, tenant):
        self._collection = collection
        self._tenant = tenant

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def add_object(self, properties=None, uuid=None, vector=None):
        tenant = self._collection._resolve_tenant(self._tenant)
        object_id = str(uuid) if uuid else str(uuid_module.uuid4())
        # Objects are keyed per tenant: two tenants may hold documents with
        # the same id without overwriting each other.
        self._collection._objects[(tenant, object_id)] = {
            'properties': dict(properties or {}),
            'vector': list(vector or []),
        }


uuid_module = uuid


class _FakeBatchManager:
    def __init__(self, collection, tenant):
        self._collection = collection
        self._tenant = tenant

    def fixed_size(self, batch_size=100):
        return _FakeBatchContext(self._collection, self._tenant)


class _FakeQueryManager:
    def __init__(self, collection, tenant):
        self._collection = collection
        self._tenant = tenant

    def _tenant_objects(self):
        tenant = self._collection._resolve_tenant(self._tenant)
        return [
            (object_id, stored)
            for (object_tenant, object_id), stored in self._collection._objects.items()
            if object_tenant == tenant
        ]

    def near_vector(self, near_vector=None, limit=10, filters=None, return_metadata=None):
        scored = []
        for object_id, stored in self._tenant_objects():
            if filters is not None and not filters.evaluate(stored['properties']):
                continue
            scored.append((object_id, stored, _cosine_distance(near_vector, stored['vector'])))
        scored.sort(key=lambda entry: entry[2])
        objects = [
            SimpleNamespace(
                uuid=object_id,
                properties=dict(stored['properties']),
                metadata=SimpleNamespace(distance=distance),
            )
            for object_id, stored, distance in scored[:limit]
        ]
        return SimpleNamespace(objects=objects)

    def fetch_objects(self, filters=None, limit=None):
        objects = []
        for object_id, stored in self._tenant_objects():
            if filters is not None and not filters.evaluate(stored['properties']):
                continue
            objects.append(
                SimpleNamespace(
                    uuid=object_id,
                    properties=dict(stored['properties']),
                    metadata=SimpleNamespace(distance=None),
                )
            )
            if limit is not None and len(objects) >= limit:
                break
        return SimpleNamespace(objects=objects)


class _FakeDataManager:
    def __init__(self, collection, tenant):
        self._collection = collection
        self._tenant = tenant

    def delete_by_id(self, uuid):
        tenant = self._collection._resolve_tenant(self._tenant)
        self._collection._objects.pop((tenant, str(uuid)), None)

    def delete_many(self, where):
        tenant = self._collection._resolve_tenant(self._tenant)
        to_delete = [
            key
            for key, stored in self._collection._objects.items()
            if key[0] == tenant and where.evaluate(stored['properties'])
        ]
        for key in to_delete:
            del self._collection._objects[key]


class _FakeTenantsManager:
    def __init__(self, collection):
        self._collection = collection

    def get(self):
        self._collection._check_available()
        return {name: SimpleNamespace(name=name) for name in self._collection._tenants}

    def create(self, tenants):
        self._collection._check_available()
        if not self._collection.mt_enabled:
            raise FakeServiceUnavailableError('collection has multi-tenancy disabled')
        for tenant in tenants:
            if tenant.name in self._collection._tenants:
                raise FakeTenantConflictError(f'tenant {tenant.name!r} already exists (409)')
            self._collection._tenants[tenant.name] = 'HOT'

    def remove(self, names):
        self._collection._check_available()
        if isinstance(names, str):
            names = [names]
        for name in names:
            if name not in self._collection._tenants:
                raise FakeTenantNotFoundError(f'tenant not found: {name}')
            del self._collection._tenants[name]
            self._collection._objects = {
                key: stored for key, stored in self._collection._objects.items() if key[0] != name
            }


class _FakeTenantView:
    """A collection handle bound to one tenant, like collection.with_tenant()."""

    def __init__(self, collection, tenant):
        self._collection = collection
        self.batch = _FakeBatchManager(collection, tenant)
        self.query = _FakeQueryManager(collection, tenant)
        self.data = _FakeDataManager(collection, tenant)
        self._tenant = tenant

    def iterator(self):
        tenant = self._collection._resolve_tenant(self._tenant)
        for (object_tenant, object_id), stored in list(self._collection._objects.items()):
            if object_tenant == tenant:
                yield SimpleNamespace(uuid=object_id, properties=dict(stored['properties']))


class FakeCollection:
    def __init__(self, client, name, mt_enabled):
        self._client = client
        self.name = name
        self.mt_enabled = mt_enabled
        self._tenants = {}
        self._objects = {}
        self.tenants = _FakeTenantsManager(self)
        self.batch = _FakeBatchManager(self, None)
        self.query = _FakeQueryManager(self, None)
        self.data = _FakeDataManager(self, None)

    def _check_available(self):
        if not self._client.available:
            raise FakeServiceUnavailableError('weaviate is temporarily unavailable')

    def _resolve_tenant(self, tenant):
        self._check_available()
        if self.mt_enabled:
            if tenant not in self._tenants:
                raise FakeTenantNotFoundError(f'tenant not found: {tenant}')
            return tenant
        return None

    def with_tenant(self, tenant):
        return _FakeTenantView(self, tenant)

    def iterator(self):
        tenant = self._resolve_tenant(None)
        for (object_tenant, object_id), stored in list(self._objects.items()):
            if object_tenant == tenant:
                yield SimpleNamespace(uuid=object_id, properties=dict(stored['properties']))


class _FakeCollectionsNamespace:
    def __init__(self, client):
        self._client = client

    def exists(self, name):
        self._client._check_available()
        return name in self._client._collections

    def create(self, name, vector_config=None, multi_tenancy_config=None, properties=None):
        self._client._check_available()
        if name in self._client._collections:
            raise ValueError(f'collection {name!r} already exists')
        mt_enabled = bool(multi_tenancy_config and multi_tenancy_config.enabled)
        collection = FakeCollection(self._client, name, mt_enabled)
        self._client._collections[name] = collection
        return collection

    def get(self, name):
        self._client._check_available()
        return self._client._collections[name]

    def delete(self, name):
        self._client._check_available()
        self._client._collections.pop(name, None)

    def list_all(self):
        self._client._check_available()
        return dict(self._client._collections)


class FakeWeaviateClient:
    def __init__(self, **connection_params):
        self.connection_params = connection_params
        self.available = True
        self._collections = {}
        self.collections = _FakeCollectionsNamespace(self)

    def _check_available(self):
        if not self.available:
            raise FakeServiceUnavailableError('weaviate is temporarily unavailable')

    def connect(self):
        self._check_available()


def _make_fake_weaviate_module():
    module = types.ModuleType('weaviate')
    module.classes = SimpleNamespace(
        init=SimpleNamespace(Auth=SimpleNamespace(api_key=lambda key: ('api_key', key))),
        config=SimpleNamespace(
            Configure=SimpleNamespace(
                Vectors=SimpleNamespace(self_provided=lambda: {'vectorizer': 'self_provided'}),
                multi_tenancy=lambda enabled=True: SimpleNamespace(enabled=enabled),
            ),
            Property=lambda name, data_type: {'name': name, 'data_type': data_type},
            DataType=SimpleNamespace(TEXT='text'),
        ),
        query=SimpleNamespace(
            Filter=_FakeFilterFactory,
            MetadataQuery=lambda distance=False: SimpleNamespace(distance=distance),
        ),
        tenants=SimpleNamespace(Tenant=lambda name: SimpleNamespace(name=name)),
    )
    module.connect_to_custom = lambda **params: FakeWeaviateClient(**params)
    return module


# ---------------------------------------------------------------------------
# Module loading with stubbed dependencies
# ---------------------------------------------------------------------------


def _load_module(name, relative_path):
    spec = importlib.util.spec_from_file_location(name, BACKEND_DIR / relative_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


fake_weaviate = _make_fake_weaviate_module()
sys.modules['weaviate'] = fake_weaviate

config_stub = types.ModuleType('open_webui.config')
config_stub.WEAVIATE_HTTP_HOST = 'weaviate.local'
config_stub.WEAVIATE_GRPC_HOST = 'weaviate.local'
config_stub.WEAVIATE_HTTP_PORT = 8080
config_stub.WEAVIATE_GRPC_PORT = 50051
config_stub.WEAVIATE_API_KEY = None
config_stub.WEAVIATE_HTTP_SECURE = False
config_stub.WEAVIATE_GRPC_SECURE = False
config_stub.WEAVIATE_SKIP_INIT_CHECKS = True
config_stub.WEAVIATE_COLLECTION_PREFIX = 'open_webui'
config_stub.ENABLE_WEAVIATE_MULTITENANCY_MODE = True
config_stub.ENABLE_MILVUS_MULTITENANCY_MODE = False
config_stub.ENABLE_QDRANT_MULTITENANCY_MODE = False
config_stub.VECTOR_DB = 'weaviate'
sys.modules['open_webui.config'] = config_stub

env_stub = types.ModuleType('open_webui.env')
env_stub.USE_SLIM = False
env_stub.RAG_METADATA_MAX_VALUE_CHARS = None
sys.modules['open_webui.env'] = env_stub

misc_stub = types.ModuleType('open_webui.utils.misc')
misc_stub.sanitize_text_for_db = lambda value: value
sys.modules['open_webui.utils.misc'] = misc_stub

fastapi_stub = types.ModuleType('fastapi')
fastapi_stub.HTTPException = type('HTTPException', (Exception,), {})
sys.modules['fastapi'] = fastapi_stub

vector_main = _load_module('open_webui.retrieval.vector.main', 'open_webui/retrieval/vector/main.py')
_load_module('open_webui.retrieval.vector.utils', 'open_webui/retrieval/vector/utils.py')
_load_module('open_webui.retrieval.vector.type', 'open_webui/retrieval/vector/type.py')
weaviate_base = _load_module(
    'open_webui.retrieval.vector.dbs.weaviate',
    'open_webui/retrieval/vector/dbs/weaviate.py',
)
weaviate_mt = _load_module(
    'open_webui.retrieval.vector.dbs.weaviate_multitenancy',
    'open_webui/retrieval/vector/dbs/weaviate_multitenancy.py',
)


def _reload_factory():
    return _load_module(
        'open_webui.retrieval.vector.factory',
        'open_webui/retrieval/vector/factory.py',
    )


def _item(item_id, text, vector, metadata=None):
    return {'id': item_id, 'text': text, 'vector': vector, 'metadata': metadata or {}}


ALICE_COLLECTION = 'user-memory-alice'
BOB_COLLECTION = 'user-memory-bob'
SHARED_TEXT = 'quarterly report'
SHARED_VECTOR = [1.0, 0.0, 0.0]


@pytest.fixture
def mt_client():
    client = weaviate_mt.WeaviateClient()
    # Two tenants holding a document with the SAME id and text.
    client.insert(ALICE_COLLECTION, [_item('doc-shared', SHARED_TEXT, SHARED_VECTOR, {'file_id': 'f-alice'})])
    client.insert(
        BOB_COLLECTION,
        [
            _item('doc-shared', SHARED_TEXT, SHARED_VECTOR, {'file_id': 'f-bob'}),
            _item('doc-bob-only', 'bob private note', [0.0, 1.0, 0.0], {'file_id': 'f-bob'}),
        ],
    )
    return client


# ---------------------------------------------------------------------------
# Isolation
# ---------------------------------------------------------------------------


def test_shared_collection_created_with_multi_tenancy(mt_client):
    fake_collection = mt_client.client._collections[mt_client.MEMORY_COLLECTION]
    assert fake_collection.mt_enabled is True
    assert set(fake_collection._tenants) == {ALICE_COLLECTION, BOB_COLLECTION}


def test_two_tenants_same_document_stay_isolated(mt_client):
    alice = mt_client.get(ALICE_COLLECTION)
    bob = mt_client.get(BOB_COLLECTION)

    assert alice.ids == [['doc-shared']]
    assert alice.documents == [[SHARED_TEXT]]
    assert alice.metadatas[0][0]['file_id'] == 'f-alice'

    assert sorted(bob.ids[0]) == ['doc-bob-only', 'doc-shared']
    # Bob's copy of the same-named document carries Bob's metadata.
    shared_index = bob.ids[0].index('doc-shared')
    assert bob.metadatas[0][shared_index]['file_id'] == 'f-bob'


def test_search_is_scoped_to_tenant(mt_client):
    result = mt_client.search(ALICE_COLLECTION, vectors=[SHARED_VECTOR], limit=10)
    assert result.ids == [['doc-shared']]
    assert result.metadatas[0][0]['file_id'] == 'f-alice'

    result = mt_client.search(BOB_COLLECTION, vectors=[SHARED_VECTOR], limit=10)
    assert sorted(result.ids[0]) == ['doc-bob-only', 'doc-shared']


def test_query_filter_is_scoped_to_tenant(mt_client):
    # Both tenants have a document with file_id metadata; each side only
    # ever sees its own.
    result = mt_client.query(ALICE_COLLECTION, filter={'file_id': 'f-bob'})
    assert result.ids == [[]]
    result = mt_client.query(BOB_COLLECTION, filter={'file_id': 'f-bob'})
    assert result.ids == [['doc-shared', 'doc-bob-only']]


def test_has_collection_tracks_tenant(mt_client):
    assert mt_client.has_collection(ALICE_COLLECTION) is True
    assert mt_client.has_collection(BOB_COLLECTION) is True
    assert mt_client.has_collection('user-memory-carol') is False


# ---------------------------------------------------------------------------
# Deletion
# ---------------------------------------------------------------------------


def test_delete_by_id_removes_only_own_tenant(mt_client):
    mt_client.delete(ALICE_COLLECTION, ids=['doc-shared'])

    assert mt_client.get(ALICE_COLLECTION) is None
    bob = mt_client.get(BOB_COLLECTION)
    assert sorted(bob.ids[0]) == ['doc-bob-only', 'doc-shared']


def test_delete_by_filter_removes_only_own_tenant(mt_client):
    mt_client.delete(BOB_COLLECTION, filter={'file_id': 'f-bob'})

    assert mt_client.get(BOB_COLLECTION) is None
    alice = mt_client.get(ALICE_COLLECTION)
    assert alice.ids == [['doc-shared']]


def test_delete_collection_removes_only_that_tenant(mt_client):
    mt_client.delete_collection(BOB_COLLECTION)

    assert mt_client.has_collection(BOB_COLLECTION) is False
    assert mt_client.get(BOB_COLLECTION) is None
    # Alice's tenant and the shared collection itself survive.
    assert mt_client.has_collection(ALICE_COLLECTION) is True
    assert mt_client.get(ALICE_COLLECTION).ids == [['doc-shared']]
    assert mt_client.MEMORY_COLLECTION in mt_client.client._collections


# ---------------------------------------------------------------------------
# Tenant id validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'bad_name',
    [
        'user-memory-alice.evil',  # dot is not a legal tenant character
        'user-memory-alice evil',  # whitespace
        'user-memory-../alice',  # path traversal attempt
        'user-memory-alice$evil',  # shell-ish metacharacter
        'user-memory-a' * 40,  # far beyond the tenant id length cap
        '',  # empty
    ],
)
def test_invalid_tenant_id_is_rejected(mt_client, bad_name):
    with pytest.raises(ValueError):
        mt_client.insert(bad_name, [_item('x', 'x', [1.0])])
    with pytest.raises(ValueError):
        mt_client.search(bad_name, vectors=[[1.0]])
    with pytest.raises(ValueError):
        mt_client.get(bad_name)
    with pytest.raises(ValueError):
        mt_client.delete(bad_name, ids=['x'])
    with pytest.raises(ValueError):
        mt_client.delete_collection(bad_name)
    # has_collection stays total and just reports "no".
    assert mt_client.has_collection(bad_name) is False
    # No tenant was created as a side effect.
    fake_collection = mt_client.client._collections[mt_client.MEMORY_COLLECTION]
    assert set(fake_collection._tenants) == {ALICE_COLLECTION, BOB_COLLECTION}


# ---------------------------------------------------------------------------
# Tenant-missing vs service-unavailable
# ---------------------------------------------------------------------------


def test_missing_tenant_reads_return_none(mt_client):
    ghost = 'user-memory-ghost'
    assert mt_client.search(ghost, vectors=[[1.0]]) is None
    assert mt_client.get(ghost) is None
    assert mt_client.query(ghost, filter={'file_id': 'x'}) is None
    # Deletes against a missing tenant are a no-op, not an error.
    mt_client.delete(ghost, ids=['doc-shared'])
    mt_client.delete_collection(ghost)
    # And nothing leaked across tenants in the process.
    assert mt_client.get(ALICE_COLLECTION).ids == [['doc-shared']]


def test_service_unavailable_raises_instead_of_falling_back(mt_client):
    mt_client.client.available = False
    try:
        with pytest.raises(FakeServiceUnavailableError):
            mt_client.search(ALICE_COLLECTION, vectors=[[1.0]])
        with pytest.raises(FakeServiceUnavailableError):
            mt_client.get(ALICE_COLLECTION)
        with pytest.raises(FakeServiceUnavailableError):
            mt_client.query(ALICE_COLLECTION, filter={'file_id': 'f-alice'})
        with pytest.raises(FakeServiceUnavailableError):
            mt_client.delete(ALICE_COLLECTION, ids=['doc-shared'])
        with pytest.raises(FakeServiceUnavailableError):
            mt_client.delete_collection(ALICE_COLLECTION)
    finally:
        mt_client.client.available = True
    # The outage must not have silently dropped or moved any data.
    assert mt_client.get(ALICE_COLLECTION).ids == [['doc-shared']]
    assert sorted(mt_client.get(BOB_COLLECTION).ids[0]) == ['doc-bob-only', 'doc-shared']


# ---------------------------------------------------------------------------
# Legacy single-tenant mode
# ---------------------------------------------------------------------------


def test_factory_selects_client_based_on_option():
    config_stub.ENABLE_WEAVIATE_MULTITENANCY_MODE = False
    try:
        factory = _reload_factory()
        client = factory.Vector.get_vector('weaviate')
        assert type(client) is weaviate_base.WeaviateClient
    finally:
        config_stub.ENABLE_WEAVIATE_MULTITENANCY_MODE = True
    factory = _reload_factory()
    client = factory.Vector.get_vector('weaviate')
    assert type(client) is weaviate_mt.WeaviateClient


def test_legacy_single_tenant_path_unchanged():
    config_stub.ENABLE_WEAVIATE_MULTITENANCY_MODE = False
    try:
        factory = _reload_factory()
        client = factory.Vector.get_vector('weaviate')

        client.insert('team-knowledge', [_item('doc-1', SHARED_TEXT, SHARED_VECTOR, {'file_id': 'f1'})])

        # One plain Weaviate class per collection, no multi-tenancy involved.
        fake_collection = client.client._collections['Team_knowledge']
        assert fake_collection.mt_enabled is False
        assert fake_collection._tenants == {}

        result = client.search('team-knowledge', vectors=[SHARED_VECTOR])
        assert result.ids == [['doc-1']]

        client.delete_collection('team-knowledge')
        assert 'Team_knowledge' not in client.client._collections
    finally:
        config_stub.ENABLE_WEAVIATE_MULTITENANCY_MODE = True
        _reload_factory()
