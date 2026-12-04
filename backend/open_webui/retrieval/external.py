import asyncio
import logging
import re
import time
from itertools import zip_longest
from typing import Any, Optional
from urllib.parse import quote

import aiohttp
from open_webui.env import AIOHTTP_CLIENT_SESSION_SSL
from open_webui.models.config import Config
from open_webui.models.knowledge import KnowledgeModel
from open_webui.retrieval.qdrant_hybrid import (
    QdrantHybridConfig,
    RouteHit,
    build_qdrant_sparse_query,
    classify_sparse_failure,
    reciprocal_rank_fuse,
)
from open_webui.utils.session_pool import get_session

log = logging.getLogger(__name__)

EXTERNAL_KNOWLEDGE_CONNECTIONS_CONFIG_KEY = 'external_knowledge.connections'
IDENTIFIER_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')

# OpenAI caps vector store search at 50 results and list pages at 100 stores.
OPENAI_VECTOR_STORE_MAX_RESULTS = 50
OPENAI_VECTOR_STORE_PAGE_SIZE = 100
# Stops a server that always reports more pages; allows 10,000 stores.
OPENAI_VECTOR_STORE_MAX_PAGES = 100


async def _get_external_connection(connection_id: str) -> Optional[dict]:
    connections = await Config.get(EXTERNAL_KNOWLEDGE_CONNECTIONS_CONFIG_KEY, []) or []
    return next((connection for connection in connections if connection.get('id') == connection_id), None)


def _get_path(data: Any, path: Optional[str], default=None):
    if not path:
        return default
    value = data
    for part in path.split('.'):
        if isinstance(value, dict):
            value = value.get(part, default)
        else:
            return default
    return value


def _normalize_result(result: dict, mapping: dict, knowledge: KnowledgeModel, distance: Optional[float] = None) -> dict:
    content = _get_path(result, mapping.get('content_field', 'content'), '')
    title = _get_path(result, mapping.get('title_field', 'title'), None)
    source = _get_path(result, mapping.get('source_field', 'source'), None)
    url = _get_path(result, mapping.get('url_field', 'url'), None)
    document_id = _get_path(result, mapping.get('document_id_field', 'document_id'), None)
    page = _get_path(result, mapping.get('page_field', 'page'), None)
    metadata = _get_path(result, mapping.get('metadata_field', 'metadata'), {}) or {}
    score = _get_path(result, mapping.get('score_field', 'score'), distance)

    if not isinstance(metadata, dict):
        metadata = {'external_metadata': metadata}

    source_name = source or title or metadata.get('source') or metadata.get('name') or knowledge.name
    metadata.update(
        {
            'name': title or metadata.get('name') or source_name,
            'source': source_name,
            'knowledge_id': knowledge.id,
            'knowledge_name': knowledge.name,
            'external': True,
        }
    )
    # An explicitly mapped citation URL wins; otherwise keep a URL already carried in the
    # payload metadata (e.g. a Qdrant point's payload.metadata.url) instead of clobbering
    # the citable source with the None produced by a top-level lookup.
    if url is not None:
        metadata['url'] = url
    # external results are not Open WebUI files, even when the payload carries a file_id
    metadata.pop('file_id', None)
    if page is not None:
        metadata['page'] = page
    if document_id is not None:
        metadata['document_id'] = document_id

    return {
        'content': content,
        'metadata': metadata,
        'distance': score,
    }


def _source_config(knowledge: KnowledgeModel) -> dict:
    external = (knowledge.meta or {}).get('external', {})
    source = external.get('source') or {}
    return source.get('config') or {}


def _root_field(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    return path.split('.')[0]


def _safe_identifier(value: str, label: str) -> str:
    if not value or not IDENTIFIER_RE.match(value):
        raise RuntimeError(f'Invalid {label}')
    return value


def _qdrant_source_mapping(source_config: dict) -> dict:
    """Field paths used to normalize Qdrant points, including citable payload fields."""
    return {
        'content_field': source_config.get('content_field') or 'payload.text',
        'metadata_field': source_config.get('metadata_field') or 'payload.metadata',
        'document_id_field': source_config.get('document_id_field') or 'id',
        'score_field': 'score',
        # Citation fields commonly live inside the Qdrant payload metadata; map them so
        # the merged fragments keep their citable source/title/url/page identity.
        'title_field': source_config.get('title_field') or 'payload.metadata.title',
        'source_field': source_config.get('source_field') or 'payload.metadata.source',
        'url_field': source_config.get('url_field') or 'payload.metadata.url',
        'page_field': source_config.get('page_field') or 'payload.metadata.page',
    }


def _qdrant_route_hit(point, mapping: dict, knowledge: KnowledgeModel, route: str, rank: int) -> RouteHit:
    # The point id is the chunk's stable identity; _normalize_result maps it into
    # metadata.document_id and preserves the payload's citable source/url fields.
    chunk = _normalize_result(point.model_dump(), mapping, knowledge, distance=point.score)
    return RouteHit(
        identity=str(point.id),
        chunk=chunk,
        rank=rank,
        score=float(getattr(point, 'score', 0.0) or 0.0),
        route=route,
    )


def _qdrant_route_hits(points, mapping: dict, knowledge: KnowledgeModel, route: str) -> list[RouteHit]:
    return [
        _qdrant_route_hit(point, mapping, knowledge, route, index)
        for index, point in enumerate(points or [])
    ]


def _stamp_chunk_metadata(chunk: dict, **markers: Any) -> dict:
    metadata = chunk.setdefault('metadata', {})
    metadata.update(markers)
    return chunk


def _merge_qdrant_hybrid_chunks(
    dense_hits: list[RouteHit],
    sparse_hits: list[RouteHit],
    hybrid: QdrantHybridConfig,
    count: int,
    fallback_reason: Optional[str],
) -> tuple[list[dict], str]:
    """Fuse the two routes by point identity and stamp provenance markers.

    Returns the ordered chunks (already cut to ``count``) and a log mode string. When the
    sparse route produced no usable hits the dense order is returned unchanged apart from
    retrieval markers.
    """
    if sparse_hits:
        # RRF merges by point identity; overlapping chunks collapse to one fragment with
        # the dense normalization (same payload) and a fused rank.
        fused = reciprocal_rank_fuse([dense_hits, sparse_hits], rrf_k=hybrid.rrf_k)
        chunks = [
            _stamp_chunk_metadata(
                dict(entry.chunk),
                retrieval_mode='hybrid_rrf',
                hybrid_rrf_score=round(entry.rrf_score, 8),
                hybrid_routes='+'.join(entry.routes),
            )
            for entry in fused[:count]
        ]
        return chunks, 'hybrid_rrf'

    chunks = []
    for hit in dense_hits[:count]:
        markers: dict[str, Any] = {'retrieval_mode': 'dense'}
        if fallback_reason is not None:
            markers['hybrid_fallback_reason'] = fallback_reason
        chunks.append(_stamp_chunk_metadata(dict(hit.chunk), **markers))
    mode = f'dense_fallback:{fallback_reason}' if fallback_reason is not None else 'dense'
    return chunks, mode


def _record_qdrant_sparse_failure(collection_name: str, sparse_field: Optional[str], exc: BaseException) -> str:
    reason = classify_sparse_failure(exc)
    log.warning(
        'External Qdrant BM25 sparse branch failed for collection %s field=%s reason=%s; '
        'degrading to dense-only ranking',
        collection_name,
        sparse_field,
        reason,
    )
    log.debug('External Qdrant sparse branch traceback', exc_info=exc)
    return reason


async def _run_qdrant_hybrid_routes(
    client,
    collection_name: str,
    vector: list[float],
    vector_field: Optional[str],
    sparse_query,
    sparse_field: str,
    count: int,
    sparse_timeout: float,
) -> tuple[Any, Any]:
    """Run the dense and BM25-sparse first-stage routes concurrently.

    Both outcomes are returned via ``gather(return_exceptions=True)`` so the caller can
    apply the dense-primary / sparse-best-effort policy. The sparse route is bounded by
    its own timeout; a timeout abandons that branch without blocking the dense route.
    """

    def _dense_search():
        return client.query_points(
            collection_name=collection_name,
            query=vector,
            using=vector_field,
            limit=count,
        )

    def _sparse_search():
        return client.query_points(
            collection_name=collection_name,
            query=sparse_query,
            using=sparse_field,
            limit=count,
        )

    async def _sparse_search_with_timeout():
        return await asyncio.wait_for(
            asyncio.to_thread(_sparse_search),
            timeout=sparse_timeout,
        )

    return await asyncio.gather(
        asyncio.to_thread(_dense_search),
        _sparse_search_with_timeout(),
        return_exceptions=True,
    )


async def _retrieve_qdrant(connection, auth_config, knowledge, query, count, embedding_function) -> list[dict]:
    try:
        from qdrant_client import QdrantClient
    except ImportError as exc:
        raise RuntimeError('qdrant-client is not installed') from exc

    if not embedding_function:
        raise RuntimeError('Embedding function is not configured')

    config = connection.get('config') or {}
    external = (knowledge.meta or {}).get('external', {})
    source = external.get('source') or {}
    collection_name = source.get('name')
    if not collection_name:
        raise RuntimeError('External source collection is not configured')
    source_config = _source_config(knowledge)
    vector_field = source_config.get('vector_field') or None

    # Per-collection opt-in: absent/false keeps the original dense-only first stage.
    hybrid = QdrantHybridConfig.from_source_config(source_config)

    vector = await embedding_function(query, prefix=await Config.get('rag.embedding_query_prefix'))

    # External Qdrant collections are addressed by their raw name; unlike the built-in
    # vector DB they are not prefixed with QDRANT_COLLECTION_PREFIX.
    client = QdrantClient(
        url=connection.get('endpoint'),
        api_key=(auth_config or {}).get('api_key'),
        timeout=config.get('timeout') or 30,
    )
    mapping = _qdrant_source_mapping(source_config)

    def _dense_search():
        return client.query_points(
            collection_name=collection_name,
            query=vector,
            using=vector_field,
            limit=count,
        )

    # Default path (hybrid disabled or misconfigured): one dense call, original output.
    if not hybrid.enabled or hybrid.config_error is not None:
        if hybrid.config_error is not None:
            log.warning(
                'External Qdrant hybrid config for collection %s is unusable (%s); '
                'falling back to the dense-only path',
                collection_name,
                hybrid.config_error,
            )
        response = await asyncio.to_thread(_dense_search)
        return [
            _normalize_result(point.model_dump(), mapping, knowledge, distance=point.score)
            for point in response.points
        ]

    sparse_field = hybrid.sparse_vector_field
    sparse_query = build_qdrant_sparse_query(query)

    started_at = time.monotonic()
    dense_outcome, sparse_outcome = await _run_qdrant_hybrid_routes(
        client,
        collection_name,
        vector,
        vector_field,
        sparse_query,
        sparse_field,
        count,
        hybrid.sparse_timeout,
    )

    # Dense is the primary route and preserves the original failure behavior: a dense
    # failure still surfaces as an error to the caller.
    if isinstance(dense_outcome, BaseException):
        raise dense_outcome

    dense_hits = _qdrant_route_hits(getattr(dense_outcome, 'points', None), mapping, knowledge, 'dense')

    # The sparse route is best-effort. No sparse index (unknown named vector), timeout or
    # any other failure follows the explicit degrade policy: dense-only ranking.
    fallback_reason: Optional[str] = None
    sparse_hits: list[RouteHit] = []
    if isinstance(sparse_outcome, BaseException):
        fallback_reason = _record_qdrant_sparse_failure(collection_name, sparse_field, sparse_outcome)
    else:
        sparse_hits = _qdrant_route_hits(getattr(sparse_outcome, 'points', None), mapping, knowledge, 'sparse')
        if not sparse_hits:
            log.info(
                'External Qdrant sparse branch returned no hits for collection %s field=%s; '
                'dense ranking stands',
                collection_name,
                sparse_field,
            )

    chunks, mode = _merge_qdrant_hybrid_chunks(dense_hits, sparse_hits, hybrid, count, fallback_reason)

    log.info(
        'external_qdrant_hybrid_retrieval knowledge_id=%s collection=%s sparse_field=%s '
        'fusion=%s rrf_k=%s dense_hits=%s sparse_hits=%s returned=%s mode=%s latency_ms=%s',
        knowledge.id,
        collection_name,
        sparse_field,
        hybrid.fusion,
        hybrid.rrf_k,
        len(dense_hits),
        len(sparse_hits),
        len(chunks),
        mode,
        round((time.monotonic() - started_at) * 1000),
    )
    return chunks


async def _retrieve_milvus(connection, auth_config, knowledge, query, count, embedding_function) -> list[dict]:
    try:
        from pymilvus import MilvusClient
    except ImportError as exc:
        raise RuntimeError('pymilvus is not installed') from exc

    if not embedding_function:
        raise RuntimeError('Embedding function is not configured')

    config = connection.get('config') or {}
    external = (knowledge.meta or {}).get('external', {})
    source = external.get('source') or {}
    collection_name = source.get('name')
    if not collection_name:
        raise RuntimeError('Milvus collection is not configured')
    source_config = _source_config(knowledge)
    vector_field = source_config.get('vector_field') or 'vector'
    content_field = source_config.get('content_field') or 'data.text'
    metadata_field = source_config.get('metadata_field') or 'metadata'

    vector = await embedding_function(query, prefix=await Config.get('rag.embedding_query_prefix'))

    def _search():
        client_kwargs = {
            'uri': connection.get('endpoint'),
        }
        token = (auth_config or {}).get('api_key') or (auth_config or {}).get('token')
        if token:
            client_kwargs['token'] = token
        if config.get('db_name'):
            client_kwargs['db_name'] = config.get('db_name')

        client = MilvusClient(**client_kwargs)
        output_fields = {
            field
            for field in (
                _root_field(content_field),
                _root_field(metadata_field),
                _root_field(source_config.get('document_id_field')),
            )
            if field and field != vector_field
        }
        kwargs = {
            'collection_name': collection_name,
            'data': [vector],
            'anns_field': vector_field,
            'limit': count,
            'output_fields': list(output_fields),
        }
        return client.search(**kwargs)

    response = await asyncio.to_thread(_search)
    mapping = {
        'content_field': content_field,
        'metadata_field': metadata_field,
        'document_id_field': source_config.get('document_id_field') or 'id',
        'score_field': 'distance',
    }

    normalized = []
    for hit in response[0] if response else []:
        item = dict(hit)
        entity = item.get('entity') or {}
        result = {
            **entity,
            'id': item.get('id') or entity.get('id'),
            'distance': item.get('distance'),
        }
        normalized.append(_normalize_result(result, mapping, knowledge, distance=item.get('distance')))
    return normalized


async def _retrieve_pgvector(connection, auth_config, knowledge, query, count, embedding_function) -> list[dict]:
    try:
        import psycopg
        from pgvector import Vector
        from pgvector.psycopg import register_vector
        from psycopg.rows import dict_row
    except ImportError as exc:
        raise RuntimeError('psycopg and pgvector are required for pgvector retrieval') from exc

    if not embedding_function:
        raise RuntimeError('Embedding function is not configured')

    config = connection.get('config') or {}
    external = (knowledge.meta or {}).get('external', {})
    source = external.get('source') or {}
    collection_name = source.get('name')
    if not collection_name:
        raise RuntimeError('pgvector collection is not configured')
    source_config = _source_config(knowledge)
    table_name = source_config.get('table_name') or 'document_chunk'
    collection_field = source_config.get('collection_field') or 'collection_name'
    content_field = source_config.get('content_field') or 'text'
    vector_field = source_config.get('vector_field') or 'vector'
    metadata_field = source_config.get('metadata_field') or 'vmetadata'
    document_id_field = source_config.get('document_id_field') or 'id'

    vector = await embedding_function(query, prefix=await Config.get('rag.embedding_query_prefix'))

    def _search():
        from psycopg import sql

        table_identifier = sql.SQL('.').join(
            sql.Identifier(_safe_identifier(part, 'table name')) for part in table_name.split('.')
        )
        collection_identifier = sql.Identifier(_safe_identifier(collection_field, 'collection field'))
        content_identifier = sql.Identifier(_safe_identifier(content_field, 'content field'))
        vector_identifier = sql.Identifier(_safe_identifier(vector_field, 'vector field'))
        document_id_identifier = sql.Identifier(_safe_identifier(document_id_field, 'document id field'))
        metadata_sql = (
            sql.Identifier(_safe_identifier(metadata_field, 'metadata field'))
            if metadata_field
            else sql.SQL("'{}'::jsonb")
        )

        with psycopg.connect(
            connection.get('endpoint'),
            row_factory=dict_row,
            connect_timeout=config.get('timeout') or 30,
        ) as conn:
            register_vector(conn)
            with conn.cursor() as cur:
                cur.execute(
                    sql.SQL(
                        """
                    SELECT {document_id} AS id,
                           {content} AS content,
                           {metadata} AS metadata,
                           {vector_column} <=> %s AS distance
                    FROM {table_name}
                    WHERE {collection} = %s
                    ORDER BY distance ASC
                    LIMIT %s
                    """
                    ).format(
                        document_id=document_id_identifier,
                        content=content_identifier,
                        metadata=metadata_sql,
                        vector_column=vector_identifier,
                        table_name=table_identifier,
                        collection=collection_identifier,
                    ),
                    (Vector(vector), collection_name, count),
                )
                return cur.fetchall()

    rows = await asyncio.to_thread(_search)
    mapping = {
        'content_field': 'content',
        'metadata_field': 'metadata',
        'document_id_field': 'id',
        'score_field': 'distance',
    }
    return [_normalize_result(row, mapping, knowledge, distance=row.get('distance')) for row in rows]


async def _openai_vector_store_request(
    connection: dict,
    auth_config: Optional[dict],
    method: str,
    path: str,
    params: Optional[dict] = None,
    json: Optional[dict] = None,
) -> dict:
    """Call an OpenAI-compatible vector store API (OpenAI, LiteLLM, Azure OpenAI v1 at /openai/v1)."""
    base_url = (connection.get('endpoint') or '').strip().rstrip('/')
    if not base_url:
        raise RuntimeError('Endpoint is not configured')

    headers = {'Accept': 'application/json'}
    api_key = (auth_config or {}).get('api_key')
    if api_key:
        headers['Authorization'] = f'Bearer {api_key}'

    timeout = aiohttp.ClientTimeout(total=(connection.get('config') or {}).get('timeout') or 30)
    session = await get_session()
    try:
        async with session.request(
            method,
            f'{base_url}{path}',
            headers=headers,
            params=params,
            json=json,
            timeout=timeout,
            ssl=AIOHTTP_CLIENT_SESSION_SSL,
        ) as r:
            if r.status >= 400:
                detail = (await r.text())[:500]
                raise RuntimeError(f'Vector store request failed ({r.status}): {detail}')
            try:
                data = await r.json(content_type=None)
            except ValueError as exc:
                raise RuntimeError(f'Vector store endpoint returned a non-JSON response ({r.status})') from exc
    except aiohttp.ClientError as exc:
        raise RuntimeError(f'Vector store request failed: {exc}') from exc

    if not isinstance(data, dict):
        raise RuntimeError('Vector store endpoint returned an unexpected response')
    return data


def get_vector_store_ids(source: dict) -> list[str]:
    """Store IDs a text-search source covers; older sources keep a single ID in `name`."""
    ids = (source.get('config') or {}).get('vector_store_ids')
    if not isinstance(ids, list):
        ids = (source.get('name') or '').split(',')
    return list(dict.fromkeys(str(store_id).strip() for store_id in ids if str(store_id).strip()))


async def _search_openai_vector_store(connection, auth_config, knowledge, vector_store_id, query, count) -> list[dict]:
    data = await _openai_vector_store_request(
        connection,
        auth_config,
        'POST',
        f'/vector_stores/{quote(vector_store_id, safe="")}/search',
        json={
            'query': query,
            'max_num_results': max(1, min(count, OPENAI_VECTOR_STORE_MAX_RESULTS)),
        },
    )

    normalized = []
    for item in data.get('data') or []:
        if not isinstance(item, dict):
            continue
        content = '\n'.join(
            part['text']
            for part in item.get('content') or []
            if isinstance(part, dict) and isinstance(part.get('text'), str) and part['text']
        )
        if not content:
            continue
        attributes = item.get('attributes') if isinstance(item.get('attributes'), dict) else {}
        result = {
            'content': content,
            'title': item.get('filename'),
            # Kept from the file's attributes, which _normalize_result would otherwise overwrite.
            'url': attributes.get('url'),
            'document_id': item.get('file_id'),
            'metadata': attributes,
            'score': item.get('score'),
        }
        normalized.append(_normalize_result(result, {}, knowledge, distance=item.get('score')))
    return normalized[:count]


async def _retrieve_openai(connection, auth_config, knowledge, query, count, embedding_function) -> list[dict]:
    # The server embeds the query, so the Open WebUI embedding model is not involved.
    source = (knowledge.meta or {}).get('external', {}).get('source') or {}
    vector_store_ids = get_vector_store_ids(source)
    if not vector_store_ids:
        raise RuntimeError('Vector store ID is not configured')

    results = await asyncio.gather(
        *(
            _search_openai_vector_store(connection, auth_config, knowledge, store_id, query, count)
            for store_id in vector_store_ids
        ),
        return_exceptions=True,
    )
    # One unreachable store should not hide the others; fail only when every store failed.
    failures = [result for result in results if isinstance(result, BaseException)]
    for store_id, result in zip(vector_store_ids, results):
        if isinstance(result, BaseException):
            log.warning('Vector store %s search failed: %s', store_id, result)
    if len(failures) == len(results):
        raise failures[0]

    # Stores may sit on different backends with incomparable scores, so interleave by rank.
    merged = [
        chunk
        for chunks_at_rank in zip_longest(*(result for result in results if not isinstance(result, BaseException)))
        for chunk in chunks_at_rank
        if chunk
    ]
    return merged[:count]


async def list_openai_vector_stores(connection: dict) -> list[dict]:
    """List the vector stores a connection can search, as {id, name, description}.

    LiteLLM's registry comes first since it covers every backend LiteLLM proxies; servers without
    it (OpenAI, Azure) are listed through the OpenAI vector stores API.
    """
    auth_config = connection.get('auth_config') or {}

    try:
        data = await _openai_vector_store_request(
            connection, auth_config, 'GET', '/vector_store/list', params={'page_size': 1000}
        )
        if isinstance(data.get('data'), list):
            return [
                {
                    'id': item['vector_store_id'],
                    'name': item.get('vector_store_name') or item['vector_store_id'],
                    'description': item.get('vector_store_description') or '',
                }
                for item in data['data']
                if isinstance(item, dict) and item.get('vector_store_id')
            ]
    except RuntimeError:
        pass

    stores = []
    after = None
    for _ in range(OPENAI_VECTOR_STORE_MAX_PAGES):
        data = await _openai_vector_store_request(
            connection,
            auth_config,
            'GET',
            '/vector_stores',
            params={'limit': OPENAI_VECTOR_STORE_PAGE_SIZE, **({'after': after} if after else {})},
        )
        items = [item for item in data.get('data') or [] if isinstance(item, dict) and item.get('id')]
        stores.extend(
            {
                'id': item['id'],
                'name': item.get('name') or item['id'],
                'description': (
                    item['metadata'].get('description') or '' if isinstance(item.get('metadata'), dict) else ''
                ),
            }
            for item in items
        )
        if not data.get('has_more') or not items:
            break
        after = data.get('last_id') or items[-1]['id']
    return stores


# A connection with `config.store_ids` lists its stores as read-only knowledge bases, like `model_ids` on
# provider connections: empty means every store the endpoint lists. The endpoint stays the source of
# truth; nothing is copied into the database, so stores added or removed upstream show up on the next listing.

VIRTUAL_KNOWLEDGE_PREFIX = 'ext:'
STORE_LIST_CACHE_TTL = 60
_store_list_cache: dict[str, tuple[float, Any, list[dict]]] = {}


def is_virtual_knowledge_id(id: Any) -> bool:
    return isinstance(id, str) and id.startswith(VIRTUAL_KNOWLEDGE_PREFIX)


async def _get_connections_with_store_ids() -> list[dict]:
    connections = await Config.get(EXTERNAL_KNOWLEDGE_CONNECTIONS_CONFIG_KEY, []) or []
    return [
        connection
        for connection in connections
        if connection.get('enabled', True) and isinstance((connection.get('config') or {}).get('store_ids'), list)
    ]


async def _get_connection_stores(connection: dict) -> list[dict]:
    """The connection's stores narrowed by Store IDs. The endpoint's list is cached briefly per
    endpoint and key; a failed listing serves the last good one."""
    cached = _store_list_cache.get(connection['id'])
    # Only what reaches the endpoint keys the cache, so Store ID edits apply on the next read.
    version = (connection.get('endpoint'), (connection.get('auth_config') or {}).get('api_key'))
    if cached and cached[1] == version and time.monotonic() - cached[0] < STORE_LIST_CACHE_TTL:
        stores = cached[2]
    else:
        try:
            stores = await list_openai_vector_stores(connection)
            _store_list_cache[connection['id']] = (time.monotonic(), version, stores)
        except RuntimeError as e:
            log.warning('Listing vector stores for connection %s failed: %s', connection['id'], e)
            stores = cached[2] if cached and cached[1] == version else []

    store_ids = (connection.get('config') or {}).get('store_ids') or []
    return [store for store in stores if store['id'] in store_ids] if store_ids else stores


def _to_virtual_knowledge(connection: dict, store: dict) -> KnowledgeModel:
    return KnowledgeModel(
        id=f'{VIRTUAL_KNOWLEDGE_PREFIX}{connection["id"]}:{store["id"]}',
        # Owned by no one, so nobody gets owner rights; reading goes through the connection's access.
        user_id='',
        name=store['name'],
        description=store.get('description') or '',
        meta={
            'source': 'external',
            'read_only': True,
            'external': {
                'connection_id': connection['id'],
                'source': {'type': 'collection', 'name': store['id'], 'config': {'vector_store_ids': [store['id']]}},
                'provider': connection.get('provider'),
                'auth_mode': 'service_account',
                'capabilities': {'retrieve': True},
            },
        },
        created_at=connection.get('created_at') or 0,
        updated_at=connection.get('updated_at') or 0,
    )


async def _can_read_connection(user_id: str, connection: dict) -> bool:
    from open_webui.models.users import Users
    from open_webui.utils.access_control import has_connection_access

    user = await Users.get_user_by_id(user_id)
    return bool(user) and await has_connection_access(user, connection)


async def _get_connection_for_virtual_knowledge(id: str) -> Optional[dict]:
    connection_id = id[len(VIRTUAL_KNOWLEDGE_PREFIX) :].partition(':')[0]
    return next((item for item in await _get_connections_with_store_ids() if item.get('id') == connection_id), None)


async def get_virtual_knowledge(id: str) -> Optional[KnowledgeModel]:
    connection = await _get_connection_for_virtual_knowledge(id)
    if not connection:
        return None
    store_id = id[len(VIRTUAL_KNOWLEDGE_PREFIX) :].partition(':')[2]
    store = next((store for store in await _get_connection_stores(connection) if store['id'] == store_id), None)
    return _to_virtual_knowledge(connection, store) if store else None


async def has_virtual_knowledge_access(user_id: str, id: str, permission: str = 'read') -> bool:
    if permission != 'read':
        return False
    connection = await _get_connection_for_virtual_knowledge(id)
    return bool(connection) and await _can_read_connection(user_id, connection)


async def list_virtual_knowledge(user_id: Optional[str] = None, query: Optional[str] = None) -> list[KnowledgeModel]:
    """Stores of every connection listing them that the user can read; no user_id means no filtering."""
    query = (query or '').lower()
    knowledge = []
    for connection in await _get_connections_with_store_ids():
        if user_id and not await _can_read_connection(user_id, connection):
            continue
        for store in await _get_connection_stores(connection):
            item = _to_virtual_knowledge(connection, store)
            if not query or query in f'{item.name} {item.description}'.lower():
                knowledge.append(item)
    return knowledge


async def retrieve_external_knowledge(
    request,
    knowledge: KnowledgeModel,
    queries: list[str],
    count: int,
    user=None,
) -> dict:
    external = (knowledge.meta or {}).get('external', {})
    connection_id = external.get('connection_id')
    if not connection_id:
        raise RuntimeError('External knowledge connection is not configured')

    connection = await _get_external_connection(connection_id)
    if not connection:
        raise RuntimeError('External knowledge connection not found')

    return await retrieve_external_knowledge_for_connection(request, knowledge, connection, queries, count, user=user)


async def retrieve_external_knowledge_for_connection(
    request,
    knowledge: KnowledgeModel,
    connection: dict,
    queries: list[str],
    count: int,
    user=None,
) -> dict:
    auth_config = connection.get('auth_config') or {}
    if not connection.get('enabled', True):
        raise RuntimeError('External knowledge connection is disabled')

    started_at = time.monotonic()
    chunks = []
    provider = (connection.get('provider') or '').lower()

    retrieve = {
        'qdrant': _retrieve_qdrant,
        'milvus': _retrieve_milvus,
        'pgvector': _retrieve_pgvector,
        'openai': _retrieve_openai,
    }.get(provider)
    if not retrieve:
        raise RuntimeError(f'Unsupported external knowledge provider: {connection.get("provider")}')

    embedding_function = getattr(request.app.state, 'EMBEDDING_FUNCTION', None)
    query_chunks = await asyncio.gather(
        *(retrieve(connection, auth_config, knowledge, query, count, embedding_function) for query in queries)
    )

    # Score direction differs per provider and metric, so merge by rank
    seen_contents = set()
    for chunks_at_rank in zip_longest(*query_chunks):
        for chunk in chunks_at_rank:
            if chunk and chunk['content'] not in seen_contents:
                seen_contents.add(chunk['content'])
                chunks.append(chunk)

    chunks = chunks[:count]
    log.info(
        'external_knowledge_retrieval knowledge_id=%s connection_id=%s provider=%s user_id=%s latency_ms=%s result_count=%s',
        knowledge.id,
        connection.get('id'),
        connection.get('provider'),
        getattr(user, 'id', None),
        round((time.monotonic() - started_at) * 1000),
        len(chunks),
    )

    return {
        'documents': [[chunk['content'] for chunk in chunks]],
        'metadatas': [[chunk['metadata'] for chunk in chunks]],
        'distances': [[chunk['distance'] for chunk in chunks]],
    }
