"""
NOTE: This vector database integration is community-supported and maintained on a best-effort basis.

Multi-tenant variant of the Weaviate backend, enabled with
ENABLE_WEAVIATE_MULTITENANCY_MODE=true.

Logical Open WebUI collections (knowledge bases, user memories, files, web
search results, ...) are folded into a small set of shared Weaviate
collections that have multi-tenancy enabled. Every create/insert/query/delete
is scoped to a validated tenant identifier derived from the Open WebUI
collection name, so teams sharing one Weaviate instance cannot read, write,
or delete each other's knowledge. When the option is off, the legacy
single-tenant client (one Weaviate class per collection) is used unchanged.
"""

import logging
import re
import uuid
from typing import Any, Dict, List, Optional, Tuple, Union

import weaviate
from open_webui.config import WEAVIATE_COLLECTION_PREFIX
from open_webui.retrieval.vector.dbs.weaviate import (
    WeaviateClient as SingleTenantWeaviateClient,
)
from open_webui.retrieval.vector.dbs.weaviate import (
    _convert_uuids_to_strings,
    _metadata_filter,
)
from open_webui.retrieval.vector.main import (
    GetResult,
    SearchResult,
    VectorItem,
)
from open_webui.retrieval.vector.utils import process_metadata

log = logging.getLogger(__name__)

# Tenant identifiers are derived from Open WebUI collection names (UUIDs and
# prefixed UUIDs such as "user-memory-<uuid>"). They are validated against a
# strict whitelist before any Weaviate call so that a crafted collection name
# can never be coerced into addressing a different tenant, and so the value
# is always a legal Weaviate tenant name. The tenant id is only ever derived
# server-side from the collection name; it is never accepted as separate
# caller input.
_SAFE_TENANT_ID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$')

# Weaviate reports a missing tenant through different exception types
# depending on the transport (REST vs gRPC) and server version, so detection
# is based on stable message fragments instead of a concrete exception class.
_TENANT_NOT_FOUND_MARKERS = (
    'tenant not found',
    'no tenant found',
    'unknown tenant',
    'tenant does not exist',
    'could not find tenant',
)


def _validate_tenant_id(tenant_id: Any) -> str:
    if not isinstance(tenant_id, str) or not _SAFE_TENANT_ID_RE.match(tenant_id):
        raise ValueError(f'Invalid Weaviate tenant id: {tenant_id!r}')
    return tenant_id


def _is_tenant_not_found(exc: Exception) -> bool:
    message = str(exc).lower()
    return any(marker in message for marker in _TENANT_NOT_FOUND_MARKERS)


def _is_tenant_conflict(exc: Exception) -> bool:
    message = str(exc).lower()
    return 'already exists' in message or 'conflict' in message or '409' in message


class WeaviateClient(SingleTenantWeaviateClient):
    """
    Multi-tenant Weaviate client.

    All operations resolve the Open WebUI collection name to
    (shared collection, tenant id) exactly once and then use that same
    validated tenant id for the actual call, so a request can never drift
    across tenant boundaries. Errors other than "tenant does not exist"
    (e.g. Weaviate temporarily unavailable) are re-raised instead of being
    swallowed: silently returning empty results would be indistinguishable
    from "no data" and could trigger fallback behaviour outside the tenant
    boundary.
    """

    def __init__(self):
        super().__init__()
        # Weaviate class names must start with a capital letter and may only
        # contain letters, numbers and underscores.
        prefix = self._sanitize_collection_name(WEAVIATE_COLLECTION_PREFIX)
        self.collection_prefix = prefix

        # Main collection types for multi-tenancy
        self.MEMORY_COLLECTION = f'{prefix}_memories'
        self.KNOWLEDGE_COLLECTION = f'{prefix}_knowledge'
        self.FILE_COLLECTION = f'{prefix}_files'
        self.WEB_SEARCH_COLLECTION = f'{prefix}_web_search'
        self.HASH_BASED_COLLECTION = f'{prefix}_hash_based'
        self.shared_collections = [
            self.MEMORY_COLLECTION,
            self.KNOWLEDGE_COLLECTION,
            self.FILE_COLLECTION,
            self.WEB_SEARCH_COLLECTION,
            self.HASH_BASED_COLLECTION,
        ]

    def _get_collection_and_tenant_id(self, collection_name: str) -> Tuple[str, str]:
        """
        Maps the traditional collection name to multi-tenant collection and tenant ID.

        Returns:
            tuple: (collection_name, tenant_id)

        WARNING: This mapping relies on current Open WebUI naming conventions for
        collection names. If Open WebUI changes how it generates collection names
        (e.g., "user-memory-" prefix, "file-" prefix, web search patterns, or hash
        formats), this mapping will break and route data to incorrect collections.
        POTENTIALLY CAUSING HUGE DATA CORRUPTION, DATA CONSISTENCY ISSUES AND INCORRECT
        DATA MAPPING INSIDE THE DATABASE.
        """
        tenant_id = collection_name

        # Check for user memory collections
        if collection_name.startswith('user-memory-'):
            return self.MEMORY_COLLECTION, _validate_tenant_id(tenant_id)

        # Check for file collections
        elif collection_name.startswith('file-'):
            return self.FILE_COLLECTION, _validate_tenant_id(tenant_id)

        # Check for web search collections
        elif collection_name.startswith('web-search-'):
            return self.WEB_SEARCH_COLLECTION, _validate_tenant_id(tenant_id)

        # Handle hash-based collections (YouTube and web URLs)
        elif len(collection_name) == 63 and all(c in '0123456789abcdef' for c in collection_name):
            return self.HASH_BASED_COLLECTION, _validate_tenant_id(tenant_id)

        else:
            return self.KNOWLEDGE_COLLECTION, _validate_tenant_id(tenant_id)

    def _ensure_mt_collection(self, mt_collection_name: str) -> None:
        """Create the shared multi-tenant collection if it does not exist yet."""
        if not self.client.collections.exists(mt_collection_name):
            self.client.collections.create(
                name=mt_collection_name,
                vector_config=weaviate.classes.config.Configure.Vectors.self_provided(),
                multi_tenancy_config=weaviate.classes.config.Configure.multi_tenancy(enabled=True),
                properties=[
                    weaviate.classes.config.Property(name='text', data_type=weaviate.classes.config.DataType.TEXT),
                ],
            )

    def _ensure_tenant(self, mt_collection_name: str, tenant_id: str):
        """Create the tenant in the shared collection if it does not exist yet."""
        collection = self.client.collections.get(mt_collection_name)
        if tenant_id in collection.tenants.get():
            return collection
        try:
            collection.tenants.create([weaviate.classes.tenants.Tenant(name=tenant_id)])
        except Exception as e:
            # A concurrent writer may have created the tenant first; that is
            # fine. Anything else (e.g. service unavailable) must surface.
            if not _is_tenant_conflict(e):
                raise
        return collection

    @staticmethod
    def _item_properties(item: VectorItem) -> Dict[str, Any]:
        properties = {'text': item['text']}
        if item['metadata']:
            clean_metadata = _convert_uuids_to_strings(process_metadata(item['metadata']))
            clean_metadata.pop('text', None)
            properties.update(clean_metadata)
        return properties

    def has_collection(self, collection_name: str) -> bool:
        """
        Check if a logical collection exists by checking for its tenant.
        """
        try:
            mt_collection_name, tenant_id = self._get_collection_and_tenant_id(collection_name)
        except ValueError:
            return False
        if not self.client.collections.exists(mt_collection_name):
            return False
        collection = self.client.collections.get(mt_collection_name)
        return tenant_id in collection.tenants.get()

    def delete_collection(self, collection_name: str) -> None:
        """
        Delete a logical collection by removing only its tenant. The shared
        collection and every other tenant's data are left untouched.
        """
        mt_collection_name, tenant_id = self._get_collection_and_tenant_id(collection_name)
        if not self.client.collections.exists(mt_collection_name):
            return
        collection = self.client.collections.get(mt_collection_name)
        try:
            collection.tenants.remove([tenant_id])
        except Exception as e:
            if _is_tenant_not_found(e):
                return
            raise

    def insert(self, collection_name: str, items: List[VectorItem]) -> None:
        mt_collection_name, tenant_id = self._get_collection_and_tenant_id(collection_name)
        self._ensure_mt_collection(mt_collection_name)
        collection = self._ensure_tenant(mt_collection_name, tenant_id)
        tenant_collection = collection.with_tenant(tenant_id)

        with tenant_collection.batch.fixed_size(batch_size=100) as batch:
            for item in items:
                item_uuid = str(uuid.uuid4()) if not item['id'] else str(item['id'])
                batch.add_object(
                    properties=self._item_properties(item),
                    uuid=item_uuid,
                    vector=item['vector'],
                )

    def upsert(self, collection_name: str, items: List[VectorItem]) -> None:
        mt_collection_name, tenant_id = self._get_collection_and_tenant_id(collection_name)
        self._ensure_mt_collection(mt_collection_name)
        collection = self._ensure_tenant(mt_collection_name, tenant_id)
        tenant_collection = collection.with_tenant(tenant_id)

        with tenant_collection.batch.fixed_size(batch_size=100) as batch:
            for item in items:
                item_uuid = str(item['id']) if item['id'] else None
                batch.add_object(
                    properties=self._item_properties(item),
                    uuid=item_uuid,
                    vector=item['vector'],
                )

    def search(
        self,
        collection_name: str,
        vectors: List[List[Union[float, int]]],
        filter: Optional[dict] = None,
        limit: int = 10,
    ) -> Optional[SearchResult]:
        mt_collection_name, tenant_id = self._get_collection_and_tenant_id(collection_name)
        if not self.client.collections.exists(mt_collection_name):
            return None

        collection = self.client.collections.get(mt_collection_name).with_tenant(tenant_id)
        weaviate_filter = _metadata_filter(filter)

        result_ids, result_documents, result_metadatas, result_distances = (
            [],
            [],
            [],
            [],
        )

        for vector_embedding in vectors:
            try:
                response = collection.query.near_vector(
                    near_vector=vector_embedding,
                    limit=limit,
                    filters=weaviate_filter,
                    return_metadata=weaviate.classes.query.MetadataQuery(distance=True),
                )
            except Exception as e:
                if _is_tenant_not_found(e):
                    # The tenant (logical collection) does not exist yet.
                    return None
                # Service-level failures (unavailable, timeout, ...) must not
                # be mistaken for "no data" — re-raise instead of falling back.
                raise

            ids = [str(obj.uuid) for obj in response.objects]
            documents = []
            metadatas = []
            distances = []

            for obj in response.objects:
                properties = dict(obj.properties) if obj.properties else {}
                documents.append(properties.pop('text', ''))
                metadatas.append(_convert_uuids_to_strings(properties))

            # Weaviate has cosine distance, 2 (worst) -> 0 (best). Re-ordering to 0 -> 1
            raw_distances = [
                (obj.metadata.distance if obj.metadata and obj.metadata.distance is not None else 2.0)
                for obj in response.objects
            ]
            distances = [(2 - dist) / 2 for dist in raw_distances]

            result_ids.append(ids)
            result_documents.append(documents)
            result_metadatas.append(metadatas)
            result_distances.append(distances)

        return SearchResult(
            **{
                'ids': result_ids,
                'documents': result_documents,
                'metadatas': result_metadatas,
                'distances': result_distances,
            }
        )

    def query(self, collection_name: str, filter: Dict, limit: Optional[int] = None) -> Optional[GetResult]:
        mt_collection_name, tenant_id = self._get_collection_and_tenant_id(collection_name)
        if not self.client.collections.exists(mt_collection_name):
            return None

        collection = self.client.collections.get(mt_collection_name).with_tenant(tenant_id)

        weaviate_filter = None
        if filter:
            for key, value in filter.items():
                prop_filter = weaviate.classes.query.Filter.by_property(name=key).equal(value)
                weaviate_filter = (
                    prop_filter
                    if weaviate_filter is None
                    else weaviate.classes.query.Filter.all_of([weaviate_filter, prop_filter])
                )

        try:
            response = collection.query.fetch_objects(filters=weaviate_filter, limit=limit)
        except Exception as e:
            if _is_tenant_not_found(e):
                return None
            raise

        ids = [str(obj.uuid) for obj in response.objects]
        documents = []
        metadatas = []

        for obj in response.objects:
            properties = dict(obj.properties) if obj.properties else {}
            documents.append(properties.pop('text', ''))
            metadatas.append(_convert_uuids_to_strings(properties))

        return GetResult(
            **{
                'ids': [ids],
                'documents': [documents],
                'metadatas': [metadatas],
            }
        )

    def get(self, collection_name: str) -> Optional[GetResult]:
        mt_collection_name, tenant_id = self._get_collection_and_tenant_id(collection_name)
        if not self.client.collections.exists(mt_collection_name):
            return None

        collection = self.client.collections.get(mt_collection_name).with_tenant(tenant_id)
        ids, documents, metadatas = [], [], []

        try:
            for item in collection.iterator():
                ids.append(str(item.uuid))
                properties = dict(item.properties) if item.properties else {}
                documents.append(properties.pop('text', ''))
                metadatas.append(_convert_uuids_to_strings(properties))
        except Exception as e:
            if _is_tenant_not_found(e):
                return None
            raise

        if not ids:
            return None

        return GetResult(
            **{
                'ids': [ids],
                'documents': [documents],
                'metadatas': [metadatas],
            }
        )

    def delete(
        self,
        collection_name: str,
        ids: Optional[List[str]] = None,
        filter: Optional[Dict] = None,
    ) -> None:
        mt_collection_name, tenant_id = self._get_collection_and_tenant_id(collection_name)
        if not self.client.collections.exists(mt_collection_name):
            return

        collection = self.client.collections.get(mt_collection_name).with_tenant(tenant_id)

        try:
            if ids:
                for item_id in ids:
                    collection.data.delete_by_id(uuid=item_id)
            elif filter:
                weaviate_filter = None
                for key, value in filter.items():
                    prop_filter = weaviate.classes.query.Filter.by_property(name=key).equal(value)
                    weaviate_filter = (
                        prop_filter
                        if weaviate_filter is None
                        else weaviate.classes.query.Filter.all_of([weaviate_filter, prop_filter])
                    )

                if weaviate_filter:
                    collection.data.delete_many(where=weaviate_filter)
        except Exception as e:
            if _is_tenant_not_found(e):
                return
            raise

    def reset(self) -> None:
        """
        Reset the database by deleting only this instance's shared
        multi-tenant collections. Unrelated collections on the same Weaviate
        instance are left untouched.
        """
        for mt_collection_name in self.shared_collections:
            try:
                if self.client.collections.exists(mt_collection_name):
                    self.client.collections.delete(mt_collection_name)
            except Exception:
                log.exception('Failed to delete Weaviate collection %s', mt_collection_name)
