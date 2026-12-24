"""Import every module ``engrava_mcp.server`` imports, so a missing one is reported at package load.

``engrava_mcp``'s ``__init__`` imports this module inside a ``try`` that turns an ``ImportError``
into :func:`engrava_mcp._compat.incompatible_engrava_message`. It stands in for importing
``engrava_mcp.server`` itself: importing ``server`` from ``__init__`` would leave it in
``sys.modules`` before ``python -m engrava_mcp.server`` runs it as ``__main__``, which makes Python
print a ``RuntimeWarning`` on every start by that command.

The import block below is a copy of the runtime imports of ``engrava_mcp/server.py``, in the same
order, so that the first import that fails is the same statement and the message quotes the same
original error. ``tests/test_preflight.py`` compares the two blocks and fails when they differ: a
change to the imports of ``server.py`` is made here as well.
"""

# ruff: noqa: F401

from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib.metadata
import itertools
import logging
import os
import queue
import signal
import sys
import threading
import time
import traceback
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

import anyio
from engrava import ReadOnlyEngrava

from engrava_mcp._compat import warn_if_engrava_out_of_range
from engrava_mcp.config import (
    _PROACTIVE_VALUE_NOT_ACCEPTED,
    _READ_ONLY_VALUE_NOT_ACCEPTED,
    CONFIG_ENV_VAR,
    DB_PATH_ENV_VAR,
    ResolvedStore,
    StoreResolutionError,
    _active_route,
    _describe_resolution_failure,
    _known_database_path,
    _proactive_enabled,
    _read_only_enabled,
    _resolve_route,
    _startup_failure_marker,
    _StartupResolutionError,
    _warn_softly,
)
from engrava_mcp.constants import (
    _CYCLE_ORDERING_NOTE,
    _RECENT_ORDERING_NOTE,
    DEFAULT_EDGE_LIST_LIMIT,
    DEFAULT_EDGE_WEIGHT,
    DEFAULT_LIST_LIMIT,
    DEFAULT_RECENT_LIMIT,
    DEFAULT_SUMMARY_LIMIT,
    DEFAULT_TOP_K,
    FIND_QUERY_EXAMPLE,
    INITIAL_CYCLE,
    MAX_PAGE_LIMIT,
    MAX_TOP_K,
    METADATA_FIELD_NAME_PATTERN,
    RESOURCE_MIME_TYPE,
    SQLITE_MAX_BOUND_INT,
    SQLITE_MIN_BOUND_INT,
    CycleFilterBound,
    EdgeDirection,
    JsonScalar,
    PageLimit,
    PageOffset,
    TopK,
)
from engrava_mcp.errors import (
    _BUSY_ERRORCODES,
    _DELETE_BUSY_MESSAGE,
    _LINK_THOUGHTS_BUSY_MESSAGE,
    _METADATA_SIZE_PATTERN,
    _SQLITE_CONSTRAINT_PRIMARYKEY,
    DUPLICATE_EDGE_MESSAGE,
    EDGE_ID_COLLISION_MESSAGE,
    EmbeddingQueryNotSupportedError,
    MalformedFindError,
    OutOfRangeBoundError,
    StoreNotReadyError,
    UnexecutableQueryError,
    UnsupportedQueryError,
    _busy_guard,
    _check_bound,
    _check_prompt_bound,
    _is_busy_error,
    _PromptBoundError,
    _residual_write_guard,
    _ResidualWriteError,
    _store_thought_busy_message,
    _tool_errors,
)
from engrava_mcp.prompts import (
    _find_related_prompt,
    _reflect_on_topic_prompt,
    _summarize_recent_prompt,
    register_prompts,
)
from engrava_mcp.provider import (
    DEBUG_ENV_VAR,
    PROACTIVE_ENV_VAR,
    READ_ONLY_ENV_VAR,
    READ_ONLY_TRUTHY_VALUES,
    StoreProvider,
    _debug_enabled,
)
from engrava_mcp.redaction import PathRedactor, redacting_log_records
from engrava_mcp.refusals import CuratedMCPServer
from engrava_mcp.registration import (
    _READ_ONLY,
    _WRITE,
    _WRITE_DESTRUCTIVE,
    _WRITE_DESTRUCTIVE_REPEATED,
    _WRITE_IDEMPOTENT,
    register_tools,
)
from engrava_mcp.resources import register_resources
from engrava_mcp.tools.actions import get_actions_impl, store_action_impl, update_action_impl
from engrava_mcp.tools.edges import (
    _metadata_filter,
    _metadata_path,
    delete_edge_impl,
    get_edges_impl,
    invalidate_edge_impl,
    link_thoughts_impl,
    list_edges_impl,
)
from engrava_mcp.tools.journal import verify_journal_impl
from engrava_mcp.tools.query import (
    _EXPLAIN_PREFIX_RE,
    _query_declares_find,
    _with_limit,
    query_memory_impl,
)
from engrava_mcp.tools.search import (
    _filter_criteria,
    search_keywords_impl,
    search_memory_impl,
)
from engrava_mcp.tools.thoughts import (
    delete_thought_impl,
    get_thought_impl,
    invalidate_thought_impl,
    list_memory_impl,
    memory_stats_impl,
    recent_thoughts_impl,
    store_thought_impl,
    update_thought_impl,
)
