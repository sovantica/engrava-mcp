"""Registers the guided retrieval prompts on a server."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from engrava_mcp.constants import (
    _RECENT_ORDERING_NOTE,
    DEFAULT_SCOPE_LITERAL,
    DEFAULT_SUMMARY_LIMIT,
    MAX_PAGE_LIMIT,
)
from engrava_mcp.errors import _check_prompt_bound, _tool_errors
from engrava_mcp.provider import StoreProvider
from engrava_mcp.tools.filters import parse_scope_list
from engrava_mcp.tools.thoughts import recent_thoughts_impl

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer


def _summarize_recent_prompt(limit: int, recent: dict[str, Any], *, scoped: bool = False) -> str:
    """Build the ``summarize_recent_memory`` prompt text.

    The text embeds the most recently written or changed thoughts already gathered
    from the store so the assistant can summarise them directly, while
    still naming the read tools and resources it can use to widen the
    picture.  Embedding is read-only: ``recent`` is the output of
    :func:`recent_thoughts_impl`.

    Args:
        limit: Number of thoughts the summary should cover, most recently
            written or changed first.
        recent: The payload returned by :func:`recent_thoughts_impl`,
            carrying a ``thoughts`` list ordered the same way
            (:data:`_RECENT_ORDERING_NOTE`).
        scoped: Whether the thoughts were read from named scopes only, which
            changes what an empty list means.

    Returns:
        A ready-to-send instruction asking for a concise summary of the
        most recently written or changed stored memory.

    """
    thoughts = recent.get("thoughts", [])
    if thoughts:
        snapshot = json.dumps(thoughts, indent=2)
        data_section = (
            f"Here are the {len(thoughts)} thoughts ({_RECENT_ORDERING_NOTE}), "
            f"as JSON:\n\n{snapshot}\n\n"
        )
    elif scoped:
        data_section = "The store holds no thoughts in those scopes to summarise.\n\n"
    else:
        data_section = "The store currently holds no thoughts to summarise.\n\n"
    return (
        f"Summarise the {limit} most recently written or changed memories in "
        "this engrava store.\n\n"
        f"{data_section}"
        "If you need more detail, "
        "read the `engrava://recent` resource or call the `memory_stats` "
        "tool; use `get_thought` to expand any single thought by its "
        "identifier. Produce a concise summary that highlights the main "
        "themes, any recurring topics, and anything that looks important "
        "or unresolved. Keep it brief — a short paragraph or a few bullet "
        "points."
    )


def _find_related_prompt(topic: str) -> str:
    """Build the ``find_related`` prompt text.

    Args:
        topic: The subject to find related thoughts about.

    Returns:
        A ready-to-send instruction asking the assistant to gather and
        synthesise thoughts related to ``topic`` using ``search_memory``.

    """
    return (
        f"Find and synthesise what this engrava memory store holds about "
        f"{topic!r}.\n\n"
        f"Use the `search_memory` tool with a query for {topic!r} (it ranks "
        "results by lexical, vector, and recency signals); you can also try "
        "`search_keywords` for an exact-term pass. Expand the most relevant "
        "hits with `get_thought` to read their full content. Then synthesise "
        "the findings into a short, organised summary of what is known about "
        f"{topic!r}, grouping related points and noting any gaps or "
        "contradictions."
    )


def _reflect_on_topic_prompt(topic: str) -> str:
    """Build the ``reflect_on_topic`` prompt text.

    Args:
        topic: The subject to reflect on.

    Returns:
        A ready-to-send instruction that scaffolds a structured reflection
        over what the store holds about ``topic``.

    """
    return (
        f"Reflect on what this engrava memory store holds about {topic!r}.\n\n"
        f"First gather the relevant memories: call `search_memory` for "
        f"{topic!r} and read the strongest hits in full with `get_thought`. "
        "Then reflect rather than merely listing: structure your response "
        "around (1) what is well established about the topic, (2) open "
        "questions or gaps in what is stored, and (3) any tensions or "
        "contradictions between thoughts. Close with one or two concrete "
        "follow-ups worth recording. Ground every observation in the "
        "retrieved thoughts."
    )


def register_prompts(server: MCPServer, provider: StoreProvider) -> None:
    """Register the guided retrieval prompts on a server.

    Three prompts are registered.  They are parameterised templates that a
    client surfaces as slash-commands or buttons; each renders a
    ready-to-send instruction guiding the assistant to gather context with
    the read tools and resources before answering.  Prompts are
    read-oriented, so — like the resources and unlike the write tools —
    they are *not* gated by the read-only environment flag and are
    advertised in every deployment:

    ``summarize_recent_memory``
        Summarise the most recently written or changed thoughts
        (:data:`_RECENT_ORDERING_NOTE`).  Takes an optional ``limit`` and an
        optional ``scopes`` (one or more scope names, or ``_default`` for the
        default scope, separated by commas; every scope without it); this
        is the one prompt that reads the store, embedding those thoughts
        (read-only) so the assistant can summarise them inline.
    ``find_related``
        Find and synthesise thoughts related to a required ``topic``.
    ``reflect_on_topic``
        Reflect over what memory holds about a required ``topic``.

    Args:
        server: The server to register prompts on.
        provider: Supplies the active store to ``summarize_recent_memory``
            at render time; the topic prompts are pure templates and do not
            use it.

    """

    @server.prompt(
        name="summarize_recent_memory",
        title="Summarise recent memory",
        description=(
            f"Summarise the thoughts {_RECENT_ORDERING_NOTE}. Optionally set how many to "
            "consider, and which scopes to read: one or more scope names separated by "
            f"commas, and {DEFAULT_SCOPE_LITERAL} for the default scope. Without scopes "
            "every scope is read."
        ),
    )
    async def summarize_recent_memory(
        limit: int = DEFAULT_SUMMARY_LIMIT, scopes: str | None = None
    ) -> str:
        # ``limit`` is wire-supplied, so an out-of-range value must surface as a
        # curated message rather than a raw typed error — guarded like the
        # tools, but not *through* the tools' own ``PageLimit`` annotation: a
        # pydantic ``Field`` constraint on the parameter would let the SDK
        # reject the value before this body runs, but on mcp 2.x the argument
        # ``ValidationError`` that rejection raises is caught by the prompt
        # SDK's own rendering step and reported to the client only as an
        # opaque "Internal server error" (see ``_PromptBoundError``). Checking
        # the bound explicitly here, first, keeps both properties: the store is
        # still never reached for a rejected value, and the client still gets
        # an actionable message.
        _check_prompt_bound("limit", limit, minimum=1, maximum=MAX_PAGE_LIMIT)
        # ``scopes`` arrives as text, so its syntax is checked here, as the resource's is,
        # and refused as a protocol error for the same reason ``limit`` is.
        selected = parse_scope_list(scopes) if scopes is not None else None
        async with _tool_errors():
            recent = await recent_thoughts_impl(
                provider.require_read(), limit=limit, scopes=selected
            )
            return _summarize_recent_prompt(limit, recent, scoped=selected is not None)

    @server.prompt(
        name="find_related",
        title="Find related thoughts",
        description="Find and synthesise stored thoughts related to a topic.",
    )
    def find_related(topic: str) -> str:
        return _find_related_prompt(topic)

    @server.prompt(
        name="reflect_on_topic",
        title="Reflect on a topic",
        description="Reflect on what stored memory holds about a topic.",
    )
    def reflect_on_topic(topic: str) -> str:
        return _reflect_on_topic_prompt(topic)
