"""Branch-aware navigation for Open WebUI chat history trees.

A chat's ``history`` is a forest of message nodes keyed by a stable message
id. Every node points at its parent through ``parentId`` and may carry a
``childrenIds`` list used for UI ordering. Editing an old question submits a
new sibling user message, regenerating an answer adds a sibling assistant
message and multi-model runs add one assistant variant per model; the older
branches stay in the map.

The built-in ``view_chat`` tool uses these helpers for its explicit branch
retrieval modes. The default current-branch walk in the tool is unchanged, so
the model's normal context still contains only the active branch.

Everything here is a pure function over one chat's ``history`` dict: no
database, request or other chat is ever touched, which keeps cross-chat and
unauthorized messages out of branch results by construction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

# Bounded retrieval defaults and hard caps. The list view never returns more
# than MAX_BRANCH_COUNT branches regardless of what the model asks for.
DEFAULT_BRANCH_COUNT = 10
MAX_BRANCH_COUNT = 50
DEFAULT_PREVIEW_CHARS = 160
MAX_PREVIEW_CHARS = 400

# A single branch path is capped in message count; content length is additionally
# bounded by the configured ``chats.view_max_chars`` (see the view_chat tool).
BRANCH_PATH_MAX_MESSAGES = 500

BRANCH_NOT_FOUND_CODE = 'branch_not_found'


def content_to_text(content: Any) -> str:
    """Render a message ``content`` value as plain text for matching/previews.

    Chat content is usually a string; multimodal messages may store a list of
    content blocks. Non-text blocks contribute nothing rather than their repr.
    """
    if content is None:
        return ''
    if isinstance(content, str):
        return content
    if isinstance(content, (int, float, bool)):
        return str(content)
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get('text')
                if isinstance(text, str):
                    parts.append(text)
        return '\n'.join(parts)
    return str(content)


def normalize_branch_count(value: Any, default: int = DEFAULT_BRANCH_COUNT) -> int:
    """Coerce a model-supplied branch count into the bounded ``[1, MAX]`` range."""
    try:
        count = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    if count < 1:
        return default
    return min(count, MAX_BRANCH_COUNT)


def normalize_preview_chars(value: Any) -> int:
    try:
        size = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return DEFAULT_PREVIEW_CHARS
    return max(1, min(size, MAX_PREVIEW_CHARS))


def clip_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)] + '…'


def node_timestamp(node: dict[str, Any]) -> Optional[int]:
    """Best-effort unix-seconds timestamp for ordering branches."""
    raw = node.get('timestamp')
    if raw is None:
        raw = node.get('created_at')
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        value = int(raw)
        # Millisecond epoch values (e.g. some status rows) normalize to seconds.
        return value // 1000 if value > 10_000_000_000 else value
    return None


def coerce_message_map(history: Any) -> dict[str, dict[str, Any]]:
    """Return the usable ``history.messages`` map keyed by stable message id."""
    if not isinstance(history, dict):
        return {}
    raw_messages = history.get('messages')
    if not isinstance(raw_messages, dict):
        return {}

    messages: dict[str, dict[str, Any]] = {}
    for message_id, message in raw_messages.items():
        if not isinstance(message_id, str) or not message_id or not isinstance(message, dict):
            continue
        # The map key is the stable identity; make sure the node agrees with it.
        messages[message_id] = message if message.get('id') == message_id else {**message, 'id': message_id}
    return messages


@dataclass
class BranchGraph:
    """Navigable parent/child graph built from one chat history map."""

    messages: dict[str, dict[str, Any]]
    raw_current_id: Optional[str]
    roots: list[str]
    leaves: list[str]
    current_head_id: Optional[str]
    insertion_order: dict[str, int]

    def parent_of(self, message_id: str) -> Optional[str]:
        parent = self.messages[message_id].get('parentId')
        return parent if isinstance(parent, str) and parent in self.messages else None

    def ordered_children(self, parent_id: str) -> list[str]:
        """Surviving children in UI order.

        ``childrenIds`` is the UI's branch order; entries whose parent link no
        longer points at this parent (or that were deleted) are ignored. Parent
        links are authoritative and append any children missing from the list,
        mirroring ``ChatMessages.get_messages_map_by_chat_id``.
        """
        parent = self.messages.get(parent_id)
        saved: list[str] = []
        if isinstance(parent, dict) and isinstance(parent.get('childrenIds'), list):
            for child_id in parent['childrenIds']:
                if (
                    isinstance(child_id, str)
                    and child_id in self.messages
                    and self.parent_of(child_id) == parent_id
                    and child_id not in saved
                ):
                    saved.append(child_id)

        seen = set(saved)
        extra = [
            message_id
            for message_id in self.messages
            if message_id not in seen and self.parent_of(message_id) == parent_id
        ]
        return saved + extra

    def ancestor_chain(self, message_id: str) -> list[str]:
        """Return ``[message_id, parent, ..., root]`` with cycle/missing guards."""
        chain: list[str] = []
        visited: set[str] = set()
        current: Optional[str] = message_id if message_id in self.messages else None
        while current and current not in visited:
            visited.add(current)
            chain.append(current)
            current = self.parent_of(current)
        return chain

    def path_to_root(self, message_id: str) -> list[str]:
        """Chronological root-to-``message_id`` path."""
        return list(reversed(self.ancestor_chain(message_id)))

    def deepest_descendant(self, message_id: str) -> str:
        """Follow the last child branch, like the frontend ``getDeepestChildId``."""
        deepest = message_id
        visited = {deepest}
        children = self.ordered_children(deepest)
        while children:
            child_id = children[-1]
            if child_id in visited:
                break
            visited.add(child_id)
            deepest = child_id
            children = self.ordered_children(deepest)
        return deepest


def build_branch_graph(history: Any) -> BranchGraph:
    """Build a :class:`BranchGraph` from a raw ``history`` dict."""
    messages = coerce_message_map(history)
    raw_current_id = history.get('currentId') if isinstance(history, dict) else None
    if not isinstance(raw_current_id, str):
        raw_current_id = None

    graph = BranchGraph(
        messages=messages,
        raw_current_id=raw_current_id,
        roots=[],
        leaves=[],
        current_head_id=None,
        insertion_order={message_id: index for index, message_id in enumerate(messages)},
    )

    graph.roots = [message_id for message_id in messages if graph.parent_of(message_id) is None]
    graph.leaves = [message_id for message_id in messages if not graph.ordered_children(message_id)]

    if raw_current_id and raw_current_id in messages:
        graph.current_head_id = graph.deepest_descendant(raw_current_id)
    else:
        # Mirrors sanitizeHistory: the newest surviving leaf is the active head.
        newest_leaf: Optional[str] = None
        newest_timestamp = -1
        for leaf_id in graph.leaves:
            timestamp = node_timestamp(messages[leaf_id])
            score = timestamp if timestamp is not None else 0
            if score > newest_timestamp or (score == newest_timestamp and newest_leaf is None):
                newest_timestamp = score
                newest_leaf = leaf_id
        graph.current_head_id = newest_leaf
    return graph


def iter_root_leaf_paths(graph: BranchGraph) -> list[list[str]]:
    """Enumerate every root-to-leaf path (one per terminal branch head)."""
    paths: list[list[str]] = []
    for root_id in graph.roots:
        # Iterative DFS carrying the current path; cycles are guarded per walk.
        stack: list[tuple[str, list[str], set[str]]] = [(root_id, [root_id], {root_id})]
        while stack:
            node_id, path, visited = stack.pop()
            children = graph.ordered_children(node_id)
            if not children:
                paths.append(path)
                continue
            # Push in reverse so the UI-ordered last child is explored first;
            # result order is normalized again by the inventory sort.
            for child_id in reversed(children):
                if child_id in visited:
                    continue
                stack.append((child_id, [*path, child_id], {*visited, child_id}))
    return paths


def _nearest_fork_point(graph: BranchGraph, path: list[str]) -> Optional[str]:
    """Deepest ancestor on the path (excluding the leaf) with sibling branches."""
    for message_id in reversed(path[:-1]):
        if len(graph.ordered_children(message_id)) > 1:
            return message_id
    return None


def _branch_text(graph: BranchGraph, path: list[str]) -> str:
    return '\n'.join(content_to_text(graph.messages[message_id].get('content')) for message_id in path).lower()


def summarize_branch(
    graph: BranchGraph,
    path: list[str],
    *,
    preview_chars: int = DEFAULT_PREVIEW_CHARS,
) -> dict[str, Any]:
    """Build the bounded, stable identity record for one root-to-leaf branch."""
    leaf_id = path[-1]
    leaf = graph.messages[leaf_id]

    assistant_nodes = [
        graph.messages[message_id] for message_id in path if graph.messages[message_id].get('role') == 'assistant'
    ]
    last_source = assistant_nodes[-1] if assistant_nodes else leaf
    preview = clip_text(content_to_text(last_source.get('content')).strip().replace('\n', ' '), preview_chars)

    timestamps = [ts for message_id in path if (ts := node_timestamp(graph.messages[message_id])) is not None]
    models = [
        node.get('model')
        for node in reversed(assistant_nodes)
        if isinstance(node.get('model'), str) and node.get('model')
    ]

    return {
        # Stable branch identity: the immutable id of the branch's head/leaf
        # message. It survives currentId switches; regenerations and multi-model
        # variants mint new head ids and therefore distinct branch identities.
        'branch_id': leaf_id,
        'branch_point_id': _nearest_fork_point(graph, path),
        'head_message_id': leaf_id,
        'root_message_id': path[0],
        'is_current': leaf_id == graph.current_head_id,
        'message_count': len(path),
        'user_message_count': sum(1 for mid in path if graph.messages[mid].get('role') == 'user'),
        'assistant_message_count': sum(1 for mid in path if graph.messages[mid].get('role') == 'assistant'),
        'last_role': leaf.get('role') or last_source.get('role') or '',
        'last_message_id': leaf_id,
        'model': models[0] if models else None,
        'updated_at': max(timestamps) if timestamps else None,
        'preview': preview,
    }


def enumerate_branches(
    graph: BranchGraph,
    *,
    query: Optional[str] = None,
    count: int = DEFAULT_BRANCH_COUNT,
    preview_chars: int = DEFAULT_PREVIEW_CHARS,
) -> dict[str, Any]:
    """Return a bounded, sorted branch inventory for a built graph."""
    needle = query.strip().lower() if isinstance(query, str) and query.strip() else None
    all_summaries: list[dict[str, Any]] = []
    matching: list[dict[str, Any]] = []

    for path in iter_root_leaf_paths(graph):
        summary = summarize_branch(graph, path, preview_chars=preview_chars)
        all_summaries.append(summary)
        if needle is None or needle in _branch_text(graph, path):
            matching.append(summary)

    def sort_key(summary: dict[str, Any]) -> tuple[int, int, str]:
        # Current branch first, then newest activity, then stable id for determinism.
        return (0 if summary['is_current'] else 1, -(summary['updated_at'] or 0), summary['branch_id'])

    matching.sort(key=sort_key)
    total_branches = len(all_summaries)
    matching_count = len(matching)
    returned = matching[:count]

    return {
        'current_id': graph.raw_current_id if graph.raw_current_id in graph.messages else None,
        'current_branch_id': graph.current_head_id,
        'branch_count': total_branches,
        'matching_branch_count': matching_count,
        'branches': returned,
        'returned_branch_count': len(returned),
        'branch_limit': count,
        'has_more': matching_count > len(returned),
    }


def build_branch_inventory(
    history: Any,
    *,
    query: Optional[str] = None,
    count: Any = DEFAULT_BRANCH_COUNT,
    preview_chars: Any = DEFAULT_PREVIEW_CHARS,
) -> dict[str, Any]:
    """Convenience: history dict in, bounded inventory dict out."""
    graph = build_branch_graph(history)
    return enumerate_branches(
        graph,
        query=query,
        count=normalize_branch_count(count),
        preview_chars=normalize_preview_chars(preview_chars),
    )


def resolve_branch_path(
    graph_or_history: BranchGraph | dict[str, Any],
    selector: str,
    *,
    branch_identity: bool = True,
) -> Optional[list[str]]:
    """Resolve a stable branch/message id to a chronological root-to-head path.

    ``branch_identity=True`` (the ``branch_id`` tool parameter): the selector
    names a branch head (the ``branch_id`` returned by the inventory); if it
    names an internal node the deterministic last-child continuation is used so
    the branch's latest source is still reachable. ``branch_identity=False``
    (the ``message_id`` parameter) returns exactly the ancestor chain ending at
    that stable message. Returns ``None`` when the selector is unknown.
    """
    graph = graph_or_history if isinstance(graph_or_history, BranchGraph) else build_branch_graph(graph_or_history)
    if not isinstance(selector, str) or not selector or selector not in graph.messages:
        return None

    if branch_identity and graph.ordered_children(selector):
        anchor = graph.deepest_descendant(selector)
    else:
        anchor = selector
    return graph.path_to_root(anchor)


def project_branch_message(node: dict[str, Any], branch_id: str) -> dict[str, Any]:
    """Project one history node into the stable identity-bearing tool shape."""
    message: dict[str, Any] = {
        'id': node.get('id'),
        'role': node.get('role', ''),
        'content': node.get('content', ''),
        'parent_id': node.get('parentId'),
        'branch_id': branch_id,
    }
    model = node.get('model')
    if isinstance(model, str) and model:
        message['model'] = model
    timestamp = node_timestamp(node)
    if timestamp is not None:
        message['timestamp'] = timestamp
    return message


def bound_branch_messages(
    messages: list[dict[str, Any]],
    *,
    max_chars: Optional[int] = None,
    max_messages: int = BRANCH_PATH_MAX_MESSAGES,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply message-count and character bounds to a chronological projection.

    Bounding keeps the newest messages (the source conclusion sits at the
    branch head), matching the historical ``view_chat`` truncation spirit.
    Returns the bounded list and a truncation descriptor (empty when unbounded).
    """
    total_messages = len(messages)
    bounded = messages
    descriptor: dict[str, Any] = {}

    if max_messages and total_messages > max_messages:
        bounded = bounded[-max_messages:]
        descriptor = {
            'truncated': True,
            'total_messages': total_messages,
            'returned_messages': len(bounded),
            'truncation_reason': 'message_limit',
        }

    if (
        max_chars
        and max_chars > 0
        and sum(len(content_to_text(message.get('content'))) for message in bounded) > max_chars
    ):
        remaining = max_chars
        kept_newest_first: list[dict[str, Any]] = []
        for message in reversed(bounded):
            if remaining <= 0:
                break
            text = content_to_text(message.get('content'))
            kept_text = text[:remaining]
            kept_message = {**message, 'content': kept_text}
            kept_newest_first.append(kept_message)
            remaining -= len(kept_text)
        bounded = list(reversed(kept_newest_first))
        descriptor = {
            'truncated': True,
            'total_messages': total_messages,
            'returned_messages': len(bounded),
        }

    return bounded, descriptor
