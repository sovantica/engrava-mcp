"""Action record tool implementations: store, list and advance."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from engrava import ActionRecord, ActionStatus, ActionType, VerificationStatus
from mcp.server.mcpserver.exceptions import ToolError

from engrava_mcp.constants import DEFAULT_LIST_LIMIT, MAX_PAGE_LIMIT, SQLITE_MAX_BOUND_INT
from engrava_mcp.errors import (
    _STORE_ACTION_BUSY_MESSAGE,
    _busy_guard,
    _check_bound,
    _store_action_guard,
)

if TYPE_CHECKING:
    from engrava import SqliteEngravaCore

    from engrava_mcp.read_only import ReadOnlyMcpStore


#: Client-facing message for ``update_action`` given neither ``status`` nor
#: ``verification_status``.  engrava answers such a call with the unchanged record,
#: which a client would read as the success of an update it never specified.
_NOTHING_TO_UPDATE_MESSAGE = (
    "update_action was given neither status nor verification_status, so there is "
    "nothing to change. Give a new status, a new verification_status, or both. "
    "Nothing was changed."
)


def _serialise(action: ActionRecord) -> dict[str, Any]:
    """Return every field of an action record, in its JSON form.

    Args:
        action: The record to serialise.

    Returns:
        A JSON-serialisable dict with ``action_id``, ``source_thought_id``,
        ``action_type``, ``intent``, ``status``, ``verification_status`` and
        ``raw_metrics_json``.

    """
    return action.model_dump(mode="json")


async def store_action_impl(
    store: SqliteEngravaCore,
    source_thought_id: str,
    action_type: ActionType,
    intent: str,
    *,
    status: ActionStatus = ActionStatus.PLANNED,
    verification_status: VerificationStatus = VerificationStatus.PENDING,
    raw_metrics_json: str | None = None,
    action_id: str | None = None,
) -> dict[str, Any]:
    """Create an action record on an existing thought.

    An :class:`~engrava.ActionRecord` is constructed from the supplied fields and
    persisted.  The defaults for ``status`` and ``verification_status`` are
    engrava's own: the ``action`` table declares ``DEFAULT 'PLANNED'`` and
    ``DEFAULT 'PENDING'``.

    Args:
        store: The store to write to.
        source_thought_id: Identifier of the thought the action belongs to.
        action_type: Classification of the action.
        intent: Description of the intended effect (non-empty).
        status: Execution status the action starts in.
        verification_status: Verification status the action starts in.
        raw_metrics_json: Optional text stored as given; it is not parsed or checked.
        action_id: Optional caller-supplied identifier.  When omitted a fresh UUID4
            is generated.

    Returns:
        A dict with an ``action`` entry carrying every field of the stored record:
        ``action_id``, ``source_thought_id``, ``action_type``, ``intent``,
        ``status``, ``verification_status`` and ``raw_metrics_json``.

    Raises:
        ValidationError: If a supplied field fails domain validation while
            :class:`~engrava.ActionRecord` is constructed, before the store is
            called, so this propagates unchanged.
        ToolError: With the id-collision message when a supplied ``action_id`` already
            exists, or the thought-not-found message when ``source_thought_id`` names
            no thought, nothing being created either way
            (:func:`~engrava_mcp.errors._store_action_guard`); or with the contention
            message when the store reports a busy database
            (:func:`~engrava_mcp.errors._busy_guard`).  Both guards wrap the one store
            call and nothing else.  Any other exception propagates unchanged.

    """
    record = ActionRecord(
        action_id=action_id if action_id is not None else str(uuid.uuid4()),
        source_thought_id=source_thought_id,
        action_type=action_type,
        intent=intent,
        status=status,
        verification_status=verification_status,
        raw_metrics_json=raw_metrics_json,
    )
    # create_action is one write unit begun BEGIN IMMEDIATE, with the insert and, for
    # a terminal status, the recompute of the thought's outcome score inside it, then
    # one commit, and nothing written after it. So a busy error here, and either
    # constraint refusal below, always means nothing was written. See _busy_guard and
    # _store_action_guard.
    async with (
        _busy_guard(_STORE_ACTION_BUSY_MESSAGE),
        _store_action_guard(record.action_id, record.source_thought_id),
    ):
        created = await store.create_action(record)
    return {"action": _serialise(created)}


async def get_actions_impl(
    store: ReadOnlyMcpStore,
    thought_id: str,
    *,
    limit: int = DEFAULT_LIST_LIMIT,
    offset: int = 0,
) -> dict[str, Any]:
    """List the actions recorded on a thought, one page at a time.

    engrava's ``get_actions`` takes neither a limit nor an offset, and its query has
    no ``ORDER BY``, so its order is undefined.  This fetches every action of the
    thought, sorts them by ``action_id`` and only then slices, so pages partition the
    set exactly once while it does not change.  The cost is one thought's actions,
    fetched whole for every page.  The order carries no meaning beyond stable paging.

    Args:
        store: The store to query.
        thought_id: Identifier of the thought whose actions to list.  An identifier
            that names no thought has no actions.
        limit: Maximum number of actions to return (page size).
        offset: Number of leading actions, in ``action_id`` order, to skip.

    Returns:
        A dict with the ``thought_id``, an ``actions`` list of JSON-serialisable
        action records, the ``count`` of actions on this page, and the ``limit`` and
        ``offset`` that were applied.

    Raises:
        OutOfRangeBoundError: If ``limit`` or ``offset`` is outside its accepted range.

    """
    _check_bound("limit", limit, minimum=1, maximum=MAX_PAGE_LIMIT)
    _check_bound("offset", offset, minimum=0, maximum=SQLITE_MAX_BOUND_INT)
    actions = sorted(await store.get_actions(thought_id), key=lambda action: action.action_id)
    page = [_serialise(action) for action in actions[offset : offset + limit]]
    return {
        "thought_id": thought_id,
        "actions": page,
        "count": len(page),
        "limit": limit,
        "offset": offset,
    }


async def update_action_impl(
    store: SqliteEngravaCore,
    action_id: str,
    *,
    status: ActionStatus | None = None,
    verification_status: VerificationStatus | None = None,
) -> dict[str, Any]:
    """Advance an action's status, its verification status, or both.

    Only the fields the caller supplies are changed; an argument given as ``None``
    leaves its stored value untouched.  engrava validates a change of ``status``
    against the action's state machine, and a value the action already holds changes
    nothing: the call returns the unchanged record and writes nothing.

    engrava runs nothing that writes after the commit of this call, so a refusal means
    no change was made and every failure is worded from the exception itself by the
    caller's own :func:`~engrava_mcp.errors._tool_errors`.  ``expected_revision`` is
    not passed.

    Args:
        store: The store to write to.
        action_id: Identifier of the action to update.
        status: New execution status, if changing.
        verification_status: New verification status, if changing.

    Returns:
        A dict with an ``action`` entry carrying every field of the record engrava
        reads back after the write.

    Raises:
        ToolError: When neither ``status`` nor ``verification_status`` is given,
            carrying :data:`_NOTHING_TO_UPDATE_MESSAGE`; the store is not called.
        ActionNotFoundError: If no action has the identifier.
        InvalidTransitionError: If the change of ``status`` is not allowed.
        StaleDataError: If another write changed the action during this call.

    """
    if status is None and verification_status is None:
        raise ToolError(_NOTHING_TO_UPDATE_MESSAGE)
    updated = await store.update_action(
        action_id, status=status, verification_status=verification_status
    )
    return {"action": _serialise(updated)}
