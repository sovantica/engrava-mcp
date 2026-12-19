"""A refusal by the input schema is told in this server's words.

The MCP SDK checks every argument against the tool's input schema before the
tool runs and answers a failure in the validation library's words: its model
name, the rejected value and a link.  The server answers such a call with one
sentence per failing argument that names the argument and the rule, and nothing
the caller sent.

* the **sweep** sends every tool, in both modes, one value per rule class its
  schema has (derived from ``tools/list`` by :mod:`tests.schema_sweep`), and
  checks the text the client receives;
* the **in-body** sample pins that a message a tool raises itself reaches the client verbatim;
* the **log** test pins what the SDK writes to its own log for a refused call;
* the **prompt** tests pin the text the client receives for each of the two ways
  ``summarize_recent_memory`` can refuse its ``limit``, so they can be told apart;
* the **unit** tests drive the sentence builder and the seam directly.
"""

from __future__ import annotations

import inspect
import logging
import threading
from typing import TYPE_CHECKING, Any

import pytest
from engrava import SqliteEngravaCore, WriteContentionError
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
from mcp.shared.exceptions import MCPError
from mcp.types import TextContent
from pydantic import BaseModel, TypeAdapter, ValidationError

import engrava_mcp.prompts as prompts_module
from engrava_mcp import build_server
from engrava_mcp.config import CONFIG_ENV_VAR, DB_PATH_ENV_VAR
from engrava_mcp.constants import MAX_PAGE_LIMIT
from engrava_mcp.prompts import register_prompts
from engrava_mcp.provider import StoreProvider
from engrava_mcp.refusals import CuratedMCPServer, describe_refusal
from engrava_mcp.server import READ_ONLY_ENV_VAR
from tests.inprocess_client import connect_client
from tests.schema_sweep import SECRET, client_for, run_sweep, sweep_cases

if TYPE_CHECKING:
    from pathlib import Path

    from mcp.types import CallToolResult

#: The sentence for an argument a prompt does not declare.
PROMPT_UNDECLARED = "Only the arguments this prompt lists are accepted."

#: The sentence a unit test passes for arguments a tool does not declare.
UNDECLARED = "Only the arguments this tool lists are accepted."

#: An argument name the caller made up, with every kind of text a leak could carry.
STRAY_KEY = f"pydantic https://secret.invalid/token {SECRET}"

#: What no refusal may contain, whatever the argument and the rule.
FORBIDDEN = ("pydantic", "errors.pydantic.dev", "validation error", "Arguments")

#: The rule classes the sweep must reach, so a derivation that stops finding a
#: kind of constraint fails here, not by passing with fewer cases.
EXPECTED_RULES = frozenset(
    {
        "wrong type: text",
        "wrong type: number",
        "wrong type: boolean",
        "wrong type: fractional number",
        "wrong type: null",
        "below the minimum",
        "above the maximum",
        "too short",
        "too long",
        "pattern miss",
        "outside the enum",
        "outside the allowed values",
        "missing required",
        "bad key",
        "nested value",
        "value is not a list",
        "nested list item",
        "array value",
        "empty list",
        "item pattern miss",
        "item wrong type",
        "too many items",
        "empty object",
        "unknown key",
        "non-string value",
        "null value",
    }
)

#: Arguments the sweep must cover, as ``(tool, argument)``: a floor, not the inventory.
EXPECTED_ARGUMENTS = frozenset(
    {
        ("list_memory", "limit"),
        ("query_memory", "offset"),
        ("search_memory", "top_k"),
        ("store_thought", "essence"),
        ("store_thought", "confidence"),
        ("store_thought", "thought_id"),
        ("store_thought", "deduplicate"),
        ("store_thought", "expires_after_seconds"),
        ("update_thought", "clear"),
        ("link_thoughts", "metadata"),
        ("link_thoughts", "weight"),
        ("list_edges", "metadata_equals"),
        ("list_edges", "metadata_in"),
        ("get_edges", "direction"),
        ("get_actions", "limit"),
        ("get_actions", "offset"),
        ("store_action", "action_type"),
        ("store_action", "intent"),
        ("store_action", "source_thought_id"),
        ("update_action", "status"),
        ("update_action", "verification_status"),
        ("store_thought", "scope"),
        ("store_thought", "metadata"),
        ("store_thought", "visibility"),
        ("update_thought", "metadata"),
        ("update_thought", "visibility"),
        ("search_memory", "scopes"),
        ("search_memory", "metadata_equals"),
        ("search_memory", "metadata_in"),
        ("search_memory", "visibility"),
        ("search_memory", "collapse_key"),
        ("search_memory", "collapse_max_per_unit"),
        ("list_memory", "scopes"),
        ("list_memory", "metadata_equals"),
        ("list_memory", "metadata_in"),
        ("list_memory", "visibility"),
        ("list_memory", "provenance_filter"),
        ("list_edges", "scopes"),
        ("list_edges", "offset"),
    }
)


@pytest.fixture
def serving(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point the server at an empty database in a read-write deployment."""
    database = tmp_path / "refusals.db"
    monkeypatch.setenv(DB_PATH_ENV_VAR, str(database))
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    monkeypatch.delenv(READ_ONLY_ENV_VAR, raising=False)
    return database


def _text(result: CallToolResult) -> str:
    """Return the text of an error result."""
    block = result.content[0]
    assert isinstance(block, TextContent)
    return block.text


#: The tools registered only in read-write mode.
WRITE_TOOLS = frozenset(
    {"store_thought", "update_thought", "link_thoughts", "store_action", "update_action"}
)

#: Rule classes only the write tools' schemas have.
WRITE_ONLY_RULES = frozenset(
    {"pattern miss", "outside the allowed values", "too short", "too long", "array value"}
)


@pytest.mark.parametrize("read_only", [False, True], ids=["read-write", "read-only"])
async def test_the_sweep_reaches_every_rule_class_and_known_argument(
    serving: Path, *, read_only: bool
) -> None:
    """The derivation covers each rule class and the known arguments, so it cannot shrink."""
    cases = await sweep_cases(read_only=read_only)
    expected_arguments = {
        pair for pair in EXPECTED_ARGUMENTS if not (read_only and pair[0] in WRITE_TOOLS)
    }
    assert expected_arguments <= {(case.tool, case.argument) for case in cases}
    expected_rules = EXPECTED_RULES - WRITE_ONLY_RULES if read_only else EXPECTED_RULES
    assert expected_rules <= {case.rule for case in cases}


@pytest.mark.parametrize("read_only", [False, True], ids=["read-write", "read-only"])
async def test_every_schema_refusal_names_the_argument_and_the_rule_only(
    serving: Path, *, read_only: bool
) -> None:
    """Each refusal is the exact sentence its schema implies and repeats no caller data."""
    rows = await run_sweep(read_only=read_only)
    assert rows
    failures = []
    for case, is_error, text in rows:
        prefix = f"Error executing tool {case.tool}: "
        sentence = text.removeprefix(prefix)
        problems = [
            is_error is not True and "was not refused",
            text != prefix + case.expected and "not the sentence the schema implies",
            any(word.lower() in text.lower() for word in FORBIDDEN) and "framework wording",
            SECRET in text and "repeats what the caller sent",
            sentence.count(case.argument) != 1 and "argument not named exactly once",
        ]
        if any(problems):
            failures.append((case.tool, case.argument, case.rule, text, [p for p in problems if p]))
    assert not failures


async def test_several_failing_arguments_get_one_sentence_each(serving: Path) -> None:
    """Each failing argument is named once, in the tool's signature order, whatever the call's."""
    async with connect_client(build_server()) as client:
        result = await client.call_tool(
            "store_thought",
            {"thought_id": "  ", "confidence": 1.5, "content": "c", "essence": "x" * 201},
        )
    assert result.is_error is True
    assert _text(result) == (
        "Error executing tool store_thought: essence must have at most 200 characters. "
        "confidence must be at most 1.0. "
        "thought_id must contain a character other than whitespace."
    )


async def test_the_rules_are_worded_from_the_schema(serving: Path) -> None:
    """The wording of each rule family is pinned exactly, once, through the client."""
    expected = [
        ("list_memory", "limit", -1, "limit must be at least 1."),
        ("list_memory", "limit", 5001, "limit must be at most 5000."),
        ("list_memory", "limit", True, "limit must be a whole number, not true, false or text."),
        ("list_memory", "include_expired", "yes", "include_expired must be true or false."),
        (
            "store_thought",
            "confidence",
            "0.5",
            "confidence must be a number, not true, false or text.",
        ),
        ("store_thought", "essence", "", "essence must have at least 1 character."),
        (
            "list_memory",
            "thought_type",
            "SIDEWAYS",
            (
                "thought_type must be 'TASK', 'OBSERVATION', 'BELIEF', 'REFLECTION', "
                "'OUTPUT_DRAFT' or 'NOTE'."
            ),
        ),
        ("get_edges", "direction", "SIDEWAYS", "direction must be 'IN', 'OUT' or 'BOTH'."),
        (
            "link_thoughts",
            "metadata",
            {"a b": 1},
            "A key in metadata may use letters, digits and underscores only.",
        ),
        (
            "link_thoughts",
            "metadata",
            {"k": {"n": 1}},
            "A value in metadata must be text, a number, true, false or null.",
        ),
        (
            "list_edges",
            "metadata_in",
            {"k": [{"n": 1}]},
            (
                "Each value in metadata_in must be a list of items that are "
                "text, a number, true, false or null."
            ),
        ),
        (
            "update_thought",
            "clear",
            ["essence"],
            "clear may only contain 'confidence' or 'metadata'.",
        ),
    ]
    async with connect_client(build_server()) as client:
        for tool, argument, value, sentence in expected:
            filler = {"thought_id": "t", "from_thought_id": "a", "to_thought_id": "b"}
            filler = {**filler, "edge_type": "ASSOCIATED", "essence": "e", "content": "c"}
            call = {name: item for name, item in filler.items() if name in _required(tool)} | {
                argument: value
            }
            result = await client.call_tool(tool, call)
            assert result.is_error is True
            assert _text(result) == f"Error executing tool {tool}: {sentence}"


def _required(tool: str) -> set[str]:
    """Return the required arguments of the tools used in the wording test."""
    return {
        "update_thought": {"thought_id"},
        "get_edges": {"thought_id"},
        "link_thoughts": {"from_thought_id", "to_thought_id", "edge_type"},
        "store_thought": {"essence", "content"},
    }.get(tool, set())


#: Messages a tool raises itself: the call and the exact text the client receives.
IN_BODY_MESSAGES = [
    (
        "update_thought",
        {"thought_id": "nope", "essence": "e"},
        (
            "Error executing tool update_thought: No thought exists with id 'nope'. "
            "Check the identifier, or use search_memory or list_memory to find it."
        ),
    ),
    (
        "update_thought",
        {"thought_id": "nope", "confidence": 0.5, "clear": ["confidence"]},
        (
            "Error executing tool update_thought: update_thought was given a value for "
            "confidence and also named confidence in clear. Give a value to change it, or "
            "name it in clear to remove it, not both. Nothing was changed."
        ),
    ),
    (
        "link_thoughts",
        {"from_thought_id": "t1", "to_thought_id": "zz", "edge_type": "ASSOCIATED"},
        (
            "Error executing tool link_thoughts: Cannot link thoughts: no thought exists with "
            "id 'zz'. Create that thought first, or correct the identifier."
        ),
    ),
    (
        "query_memory",
        {"query": "DROP TABLE x"},
        (
            "Error executing tool query_memory: query_memory accepts only FIND queries and "
            "the query could not be parsed as one. Use the FIND command, for example: "
            "FIND thoughts WHERE lifecycle_status = 'ACTIVE' LIMIT 10"
        ),
    ),
]

#: The exact text the client receives when ``delete_thought`` meets a busy store.
BUSY_MESSAGE = (
    "Error executing tool delete_thought: The memory store is busy: another writer is "
    "holding the same database, so this write could not start in time. Nothing was changed, "
    "and retrying the call is safe. Pause briefly, then retry."
)


async def test_messages_a_tool_raises_itself_reach_the_client_verbatim(
    serving: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sample of messages a tool raises itself reaches the client byte for byte."""

    async def _contended(self: SqliteEngravaCore, *args: object, **kwargs: object) -> None:
        raise WriteContentionError(operation="delete_thought", attempts=1)

    async with connect_client(build_server()) as client:
        stored = await client.call_tool(
            "store_thought", {"essence": "e", "content": "c", "thought_id": "t1"}
        )
        assert stored.is_error is False
        for tool, arguments, message in IN_BODY_MESSAGES:
            result = await client.call_tool(tool, arguments)
            assert result.is_error is True
            assert _text(result) == message
        monkeypatch.setattr(SqliteEngravaCore, "delete_thought", _contended)
        busy = await client.call_tool("delete_thought", {"thought_id": "t1"})
        assert busy.is_error is True
        assert _text(busy) == BUSY_MESSAGE


def _sdk_records(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Return the messages the SDK logged about tool calls."""
    return [
        record.getMessage()
        for record in caplog.records
        if record.name.startswith("mcp.") and "Tool" in record.getMessage()
    ]


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("list_edges", {"metadata_equals": {"secret.token": {"inner_key": 1}}}),
        ("list_edges", {"metadata_in": {"secret.token": "plain"}}),
        (
            "link_thoughts",
            {
                "from_thought_id": "a",
                "to_thought_id": "b",
                "edge_type": "ASSOCIATED",
                "metadata": {"secret.token": {"inner_key": 1}},
            },
        ),
        (
            "link_thoughts",
            {
                "from_thought_id": "a",
                "to_thought_id": "b",
                "edge_type": "ASSOCIATED",
                "metadata": {"fine_key": {"inner_key": 1}},
            },
        ),
    ],
    ids=["equals-nested", "in-not-a-list", "metadata-bad-key", "metadata-nested-value"],
)
async def test_the_sdk_log_line_carries_no_caller_key_or_value(
    serving: Path,
    caplog: pytest.LogCaptureFixture,
    tool: str,
    arguments: dict[str, Any],
) -> None:
    """The SDK logs the curated sentence for a refusal, never a failing location."""
    caplog.set_level(logging.DEBUG)
    async with connect_client(build_server()) as client:
        result = await client.call_tool(tool, arguments)
    assert result.is_error is True
    records = _sdk_records(caplog)
    assert len(records) == 1
    (record,) = records
    for caller_data in ("secret", "token", "inner_key", "fine_key", "plain"):
        assert caller_data not in record
    assert record.startswith(f"Tool '{tool}' failed: ")
    assert "rejected arguments" not in record


@pytest.mark.parametrize("value", ["abc", "2.5", "", "true"])
async def test_a_prompt_limit_that_is_not_a_whole_number_is_refused_in_words(
    serving: Path, value: str
) -> None:
    """A limit that is not a whole number is refused with the argument and the rule."""
    async with connect_client(build_server()) as client:
        with pytest.raises(MCPError) as excinfo:
            await client.get_prompt("summarize_recent_memory", {"limit": value})
    assert str(excinfo.value) == "limit must be a whole number."


@pytest.mark.parametrize("value", ["abc", "-1", "0", "5001"])
async def test_the_two_refusals_of_the_prompt_limit_differ_and_neither_reads_the_store(
    serving: Path, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    """The client's text shows which check refused the limit; neither refusal reads the store."""
    store_reads: list[int] = []
    real = prompts_module.recent_thoughts_impl

    async def _recording(
        store: SqliteEngravaCore, *, limit: int, scopes: object = None
    ) -> dict[str, object]:
        store_reads.append(limit)
        return await real(store, limit=limit, scopes=scopes)

    monkeypatch.setattr(prompts_module, "recent_thoughts_impl", _recording)
    async with connect_client(build_server()) as client:
        with pytest.raises(MCPError) as excinfo:
            await client.get_prompt("summarize_recent_memory", {"limit": value})
        # Control: an in-range limit reaches the body through the same recorder, so
        # the empty list below is the refusal and not a recorder that sees nothing.
        await client.get_prompt("summarize_recent_memory", {"limit": "2"})
    assert store_reads == [2]
    protocol = "limit must be a whole number."
    in_body = f"limit must be between 1 and 5000; received {value}."
    assert str(excinfo.value) == (protocol if value == "abc" else in_body)


@pytest.mark.parametrize("read_only", [False, True], ids=["read-write", "read-only"])
async def test_every_prompt_argument_refusal_is_the_sentence_its_rule_implies(
    serving: Path, *, read_only: bool
) -> None:
    """Each prompt, in both modes, answers a missing or malformed argument in words."""
    async with client_for(read_only=read_only) as client:
        prompts = (await client.list_prompts()).prompts
        assert {prompt.name for prompt in prompts} == {
            "summarize_recent_memory",
            "find_related",
            "reflect_on_topic",
        }
        cases: list[tuple[str, dict[str, str], str]] = []
        for prompt in prompts:
            cases.extend(
                (prompt.name, {}, f"{argument.name} is required.")
                for argument in prompt.arguments or []
                if argument.required
            )
        cases.extend(
            ("summarize_recent_memory", {"limit": value}, "limit must be a whole number.")
            for value in (f"{SECRET}-text", "2.5", "", "true")
        )
        cases.extend(
            (
                "summarize_recent_memory",
                {"limit": str(value)},
                f"limit must be between 1 and {MAX_PAGE_LIMIT}; received {value}.",
            )
            for value in (0, -1, MAX_PAGE_LIMIT + 1)
        )
        for prompt in prompts:
            fillers = {a.name: "tea" for a in prompt.arguments or [] if a.required}
            cases.append((prompt.name, {**fillers, STRAY_KEY: f"{SECRET}-v"}, PROMPT_UNDECLARED))
            cases.append(
                (prompt.name, {**fillers, STRAY_KEY: "v", "other": "v"}, PROMPT_UNDECLARED)
            )
        cases.append(
            (
                "summarize_recent_memory",
                {"limit": f"{SECRET}-text", STRAY_KEY: "v"},
                f"limit must be a whole number. {PROMPT_UNDECLARED}",
            )
        )
        assert len(cases) == 16
        for name, arguments, sentence in cases:
            with pytest.raises(MCPError) as excinfo:
                await client.get_prompt(name, arguments)
            assert str(excinfo.value) == sentence
            assert SECRET not in str(excinfo.value)


def test_each_prompt_keeps_its_synchronous_or_asynchronous_kind() -> None:
    """A synchronous prompt stays synchronous, so the SDK keeps running it in a worker thread."""
    server = build_server()
    kinds = {
        prompt.name: inspect.iscoroutinefunction(prompt.fn)
        for prompt in server._prompt_manager.list_prompts()
    }
    assert kinds == {
        "summarize_recent_memory": True,
        "find_related": False,
        "reflect_on_topic": False,
    }


async def test_a_synchronous_prompt_body_runs_off_the_event_loop_thread(
    serving: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The body of a synchronous prompt does not block the event loop."""
    threads: dict[str, int] = {}

    def _record(name: str, real: Any) -> Any:  # noqa: ANN401 -- wraps either builder
        def wrapped(topic: str) -> str:
            threads[name] = threading.get_ident()
            return str(real(topic))

        return wrapped

    for name, builder in (
        ("find_related", "_find_related_prompt"),
        ("reflect_on_topic", "_reflect_on_topic_prompt"),
    ):
        monkeypatch.setattr(
            prompts_module, builder, _record(name, getattr(prompts_module, builder))
        )
    loop_thread = threading.get_ident()
    async with connect_client(build_server()) as client:
        await client.get_prompt("find_related", {"topic": "tea"})
        await client.get_prompt("reflect_on_topic", {"topic": "tea"})
    assert set(threads) == {"find_related", "reflect_on_topic"}
    assert loop_thread not in threads.values()


class _StoredRecord(BaseModel):
    """A stored record whose field a prompt body fails to read."""

    private_stored_field: int


async def test_a_prompt_body_failure_is_not_taken_for_a_refused_argument(
    serving: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Valid arguments whose body raises a validation failure stay an opaque internal error."""

    def _unreadable(*_args: object, **_kwargs: object) -> None:
        _StoredRecord.model_validate({"private_stored_field": "not a number"})

    monkeypatch.setattr(prompts_module, "_check_prompt_bound", _unreadable)
    monkeypatch.setattr(prompts_module, "_find_related_prompt", _unreadable)
    async with connect_client(build_server()) as client:
        for name, arguments in (
            ("summarize_recent_memory", {"limit": "2"}),
            ("find_related", {"topic": "tea"}),
        ):
            with pytest.raises(MCPError) as excinfo:
                await client.get_prompt(name, arguments)
            assert str(excinfo.value) == "Internal server error"
            assert "private_stored_field" not in str(excinfo.value)


async def test_a_prompt_result_that_is_not_a_message_stays_an_internal_error(
    serving: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A body returning an invalid message for valid arguments is not a refused argument."""

    def _invalid(_topic: str) -> dict[str, str]:
        return {"role": "bad", "content": f"{SECRET}-secret"}

    monkeypatch.setattr(prompts_module, "_find_related_prompt", _invalid)
    monkeypatch.setattr(prompts_module, "_reflect_on_topic_prompt", _invalid)
    async with connect_client(build_server()) as client:
        for name in ("find_related", "reflect_on_topic"):
            with pytest.raises(MCPError) as excinfo:
                await client.get_prompt(name, {"topic": "tea"})
            assert str(excinfo.value) == "Internal server error"


#: Argument sets whose verdict the SDK's parsing and the pre-check must share.
PARITY_LIMITS: list[object] = [
    "5", "  5", "5 ", "05", "+5", "5.0", "5.5", "1e1", "1_0", "\u0665", "", "abc", "true",
    "nan", "inf", "-1", "0", "1", "5000", "5001", "99999999999999999999",
    5, 5.0, 5.5, True, None, ["5"],
]  # fmt: skip
PARITY_TOPICS: list[object] = ["tea", "", "  ", "\u00e9", 5, 5.0, True, None, ["tea"], b"tea"]


def _parity_calls() -> list[tuple[str, dict[str, object]]]:
    """Return every prompt call whose accept or refuse verdict is compared."""
    calls: list[tuple[str, dict[str, object]]] = [
        ("summarize_recent_memory", {}),
        ("summarize_recent_memory", {"other": "x"}),
        ("summarize_recent_memory", {"limit": "5", "other": "x"}),
        ("find_related", {}),
        ("find_related", {"topic": "tea", "other": "x"}),
        ("reflect_on_topic", {"other": "x"}),
    ]
    calls.extend(("summarize_recent_memory", {"limit": value}) for value in PARITY_LIMITS)
    for name in ("find_related", "reflect_on_topic"):
        calls.extend((name, {"topic": value}) for value in PARITY_TOPICS)
    return calls


async def test_the_argument_check_agrees_with_the_sdks_own_parsing(
    store: SqliteEngravaCore,
) -> None:
    """For each call, the check refuses exactly when the SDK's own argument parsing does."""
    plain = MCPServer("parity-plain")
    curated = CuratedMCPServer("parity-curated")
    for server in (plain, curated):
        provider = StoreProvider()
        provider.set(store)
        register_prompts(server, provider)
    disagreements = []
    refused = accepted = 0
    for name, arguments in _parity_calls():
        try:
            await plain.get_prompt(name, arguments)
            sdk_refuses = False
        except ValueError:
            sdk_refuses = True
        except MCPError:
            sdk_refuses = False  # the range guard in the body: parsing accepted the value
        check, _declared = curated._prompt_checks[name]
        try:
            check(**arguments)
            check_refuses = False
        except ValidationError:
            check_refuses = True
        refused += sdk_refuses
        accepted += not sdk_refuses
        if sdk_refuses != check_refuses:
            disagreements.append((name, arguments, sdk_refuses, check_refuses))
    assert not disagreements
    # Control: both verdicts occur, so agreement is not two checks that always say yes.
    assert refused > 10
    assert accepted > 10


class _Model(BaseModel):
    """A model whose failures stand for kinds of error the tools' schemas cannot produce."""

    nested: dict[str, list[int]] = {}


def _validation_error(value: object) -> ValidationError:
    """Return the failure of validating ``value`` as a :class:`_Model`."""
    with pytest.raises(ValidationError) as excinfo:
        _Model.model_validate(value)
    return excinfo.value


class TestDescribeRefusal:
    """The sentence builder, on failures the tools' schemas do not produce."""

    def test_an_unmapped_type_still_names_the_argument(self) -> None:
        error = _validation_error({"nested": 5})
        assert (
            describe_refusal(error, declared=frozenset({"nested"}), undeclared=UNDECLARED)
            == "nested must be an object."
        )
        error = _validation_error({"nested": {"k": ["x"]}})
        assert (
            describe_refusal(error, declared=frozenset({"nested"}), undeclared=UNDECLARED)
            == "nested does not match this tool's input schema."
        )

    def test_a_failure_with_no_argument_says_so_without_the_value(self) -> None:
        error = _validation_error(f"{SECRET}-text")
        sentence = describe_refusal(error, declared=frozenset(), undeclared=UNDECLARED)
        assert sentence == "The input does not match this tool's input schema."
        assert SECRET not in sentence

    def test_an_undeclared_name_is_told_once_without_the_name(self) -> None:
        with pytest.raises(ValidationError) as excinfo:
            TypeAdapter(dict[str, int]).validate_python({STRAY_KEY: "a", "other": "b", "ok": "c"})
        sentence = describe_refusal(
            excinfo.value, declared=frozenset({"ok"}), undeclared=UNDECLARED
        )
        assert sentence == f"ok must be a whole number, not true, false or text. {UNDECLARED}"

    def test_a_prompt_names_a_whole_number_without_the_text_clause(self) -> None:
        with pytest.raises(ValidationError) as excinfo:
            TypeAdapter(dict[str, int]).validate_python({"limit": "abc"})
        sentence = describe_refusal(
            excinfo.value,
            declared=frozenset({"limit"}),
            undeclared=UNDECLARED,
            whole_number="a whole number",
        )
        assert sentence == "limit must be a whole number."


class TestTheSeam:
    """What the server does with errors that are not a refusal by the schema."""

    async def test_a_crash_keeps_its_generic_text_even_with_a_validation_cause(self) -> None:
        """A tool body's own validation failure is a crash, so its answer is not replaced."""
        server = CuratedMCPServer("seam")

        @server.tool()
        def boom() -> str:
            _Model.model_validate({"nested": 5})
            return "unreachable"

        with pytest.raises(ToolError) as excinfo:
            await server.call_tool("boom", {})
        assert str(excinfo.value) == "Error executing tool boom"
        assert isinstance(excinfo.value.__cause__, ValidationError)

    async def test_a_curated_message_raised_from_a_validation_failure_passes(self) -> None:
        """A tool's own message keeps its text even when it was raised from a validation failure."""
        server = CuratedMCPServer("seam")

        @server.tool()
        def refuse() -> str:
            try:
                _Model.model_validate({"nested": 5})
            except ValidationError as exc:
                msg = "curated by the tool"
                raise ToolError(msg) from exc
            return "unreachable"

        with pytest.raises(ToolError) as excinfo:
            await server.call_tool("refuse", {})
        assert str(excinfo.value) == "Error executing tool refuse: curated by the tool"

    async def test_a_result_that_fails_conversion_is_a_crash_not_a_refusal(self) -> None:
        """A validation failure after the tool returns never carries a curated refusal."""
        server = CuratedMCPServer("seam")

        @server.tool()
        def wrong_shape() -> _Model:
            return {"nested": {"k": ["x"]}}  # type: ignore[return-value]  # an invalid result

        with pytest.raises(ToolError) as excinfo:
            await server.call_tool("wrong_shape", {})
        assert str(excinfo.value) == "Error executing tool wrong_shape"
        assert isinstance(excinfo.value, UnexpectedToolError)

    async def test_a_curated_message_passes_with_its_cause(self) -> None:
        server = CuratedMCPServer("seam")

        @server.tool()
        def refuse() -> str:
            msg = "curated by the tool"
            raise ToolError(msg)

        with pytest.raises(ToolError) as excinfo:
            await server.call_tool("refuse", {})
        assert str(excinfo.value) == "Error executing tool refuse: curated by the tool"
        assert isinstance(excinfo.value.__cause__, ToolError)

    async def test_an_unknown_tool_is_answered_as_the_sdk_words_it(self) -> None:
        server = CuratedMCPServer("seam")
        with pytest.raises(ToolError) as excinfo:
            await server.call_tool("absent", {})
        assert str(excinfo.value) == "Unknown tool: absent"

    async def test_a_refusal_carries_no_cause(self) -> None:
        server = CuratedMCPServer("seam")

        @server.tool()
        def count(limit: int) -> int:
            return limit

        with pytest.raises(ToolError) as excinfo:
            await server.call_tool("count", {"limit": "x"})
        assert excinfo.value.__cause__ is None
        assert str(excinfo.value) == (
            "Error executing tool count: limit must be a whole number, not true, false or text."
        )

    async def test_a_prompt_failure_that_is_not_an_argument_is_raised_as_the_sdk_words_it(
        self,
    ) -> None:
        server = CuratedMCPServer("seam")
        with pytest.raises(ValueError, match="Unknown prompt: absent"):
            await server.get_prompt("absent", {})


class TestThePromptSignature:
    """The prompt override takes whatever keyword the installed SDK's ``prompt`` takes."""

    async def test_a_prompt_registered_without_an_extra_keyword_is_listed_as_before(self) -> None:
        server = CuratedMCPServer("seam")

        @server.prompt("plain", "A title", "A description")
        def plain(topic: str) -> str:
            return topic

        async with connect_client(server) as client:
            listed = (await client.list_prompts()).prompts
        assert [(p.name, p.title, p.description) for p in listed] == [
            ("plain", "A title", "A description")
        ]
        assert listed[0].meta is None
        assert set(server._prompt_checks) == {"plain"}

    @pytest.mark.skipif(
        "meta" not in inspect.signature(MCPServer.prompt).parameters,
        reason="the installed MCP SDK's prompt() has no meta keyword (added in mcp 2.4)",
    )
    async def test_the_sdks_meta_keyword_reaches_the_listed_prompt(self) -> None:
        server = CuratedMCPServer("seam")

        @server.prompt("tagged", meta={"origin": "test"})
        def tagged(topic: str) -> str:
            return topic

        @server.prompt("by_position", None, None, None, {"origin": "position"})
        def by_position(topic: str) -> str:
            return topic

        async with connect_client(server) as client:
            listed = (await client.list_prompts()).prompts
        assert {p.name: p.model_dump(by_alias=True)["_meta"] for p in listed} == {
            "tagged": {"origin": "test"},
            "by_position": {"origin": "position"},
        }
        assert set(server._prompt_checks) == {"tagged", "by_position"}

    def test_a_keyword_the_sdk_does_not_know_is_refused_by_the_sdk(self) -> None:
        server = CuratedMCPServer("seam")
        with pytest.raises(TypeError, match="not_a_keyword"):
            server.prompt("odd", not_a_keyword=1)
