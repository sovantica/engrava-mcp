"""Bindings for the example ``engrava.yaml``, the ``hooks:`` fragment and the provider names.

The YAML is read from the document, parsed in full and compared with the approved mapping before
anything runs; the only thing a case adds is a ``database`` sibling of its own.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import sys
from typing import TYPE_CHECKING

import httpx
import pytest
import yaml
from engrava import load_config, resolve_embedding_provider
from engrava.embeddings.openai_compatible import OpenAICompatibleProvider

from engrava_mcp.config import resolve_store
from tests.docs.harness import McpProcess, hermetic_env, resolve_in_environment
from tests.docs.registry import example
from tests.docs.support import (
    comment_after_value,
    load_yaml,
    replace_scalar,
    same_structure,
    thought_count,
    use_documents,
    with_fence_body,
    yaml_text,
    yaml_with_database,
)

if TYPE_CHECKING:
    from pathlib import Path

#: The value the example's key reference resolves to under test.
SENTINEL_KEY = "sentinel-api-key"

#: The provider class each documented provider name selects.
PROVIDER_CLASSES = {
    "ollama": "OllamaProvider",
    "openai-compatible": "OpenAICompatibleProvider",
    "sentence-transformer": "SentenceTransformerProvider",
    "huggingface": "HuggingFaceProvider",
}


#: A hooks class that records the id of every thought stored to the file ``HOOK_LOG`` names.
HOOKS_PACKAGE = {
    "my_package/__init__.py": "",
    "my_package/hooks.py": (
        "import os\n"
        "\n"
        "from engrava import DefaultEngravaHooks\n"
        "\n"
        "\n"
        "class MyHooks(DefaultEngravaHooks):\n"
        "    async def on_store(self, thought):\n"
        "        with open(os.environ['HOOK_LOG'], 'a', encoding='utf-8') as log:\n"
        "            log.write(thought.thought_id + '\\n')\n"
        "        return thought\n"
    ),
}


async def _server_provider_class(
    monkeypatch: pytest.MonkeyPatch, embeddings: dict[str, str], tmp_path: Path
) -> str:
    """Open the store the way the server does and name the class of its embedding provider.

    The mapping is placed in the shape of the README example as its ``embeddings`` section and
    handed to the server's own route, ``resolve_store`` on ``ENGRAVA_MCP_CONFIG``. No provider is
    called: it is only constructed, so nothing touches the network.
    """
    name = embeddings["provider"]
    config = tmp_path / f"{name}.yaml"
    config.write_text(
        yaml.safe_dump(
            {"database": {"path": str(tmp_path / f"{name}.db")}, "embeddings": embeddings}
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv(example("I15a.config").text, str(config))
    monkeypatch.delenv(example("I15a.db").text, raising=False)
    resolved = await resolve_store(read_only=False)
    try:
        provider = resolved.store._embedding_provider  # type: ignore[union-attr]  # read-write store
        assert provider is not None
        return type(provider).__name__
    finally:
        await resolved.aclose()


def _example_yaml_for(tmp_path: Path) -> Path:
    """Write the README example with its one placeholder path replaced by a case file.

    The path is the ``database.path`` scalar of the parsed example, and only that scalar is
    replaced, so a comment that repeats the placeholder or any other harmless edit of the example
    does not change what is replaced.
    """
    text = yaml_text(example("R3"), "yaml")
    placeholder = example("R3").entry.approved["yaml"]["database"]["path"]
    assert load_yaml(text)["database"]["path"] == placeholder
    path = tmp_path / "engrava.yaml"
    path.write_text(
        replace_scalar(text, ("database", "path"), str(tmp_path / "memory.db")), encoding="utf-8"
    )
    return path


def check_embedding_request(
    request: httpx.Request, *, url: str, key: str, model: str, text: str
) -> None:
    """Require the request that embeds one text to be the one the endpoint's API takes.

    A POST to the endpoint, authorized with the key, typed as JSON, naming the model and carrying
    the one text, as the API allows it: a list holding the text, or the text itself.

    Raises:
        AssertionError: When any part of the request is not what the API takes.

    """
    assert request.method == "POST"
    assert str(request.url) == url
    assert request.headers["authorization"] == f"Bearer {key}"
    media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    assert media_type == "application/json", f"the body is typed {media_type!r}, not JSON"
    body = json.loads(request.content)
    assert body.get("model") == model
    assert body.get("input") in (text, [text]), "the request must carry the text being embedded"


async def test_example_config_embedding_call_sends_its_model_to_the_default_endpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """One embedding call by the example's provider sends its model to the default endpoint."""
    approved = example("R3").entry.approved["yaml"]["embeddings"]
    assert (approved["provider"], approved["model"]) == (
        "openai-compatible",
        "text-embedding-3-small",
    )
    assert "base_url" not in approved
    key_name = example("I17.span").text.removeprefix("${").removesuffix("}")
    monkeypatch.setenv(key_name, SENTINEL_KEY)
    config = load_config(_example_yaml_for(tmp_path))
    assert config.embeddings is not None
    assert config.embeddings.base_url is None
    provider = resolve_embedding_provider(config.embeddings)
    assert provider is not None

    default_base = (
        inspect.signature(OpenAICompatibleProvider.__init__).parameters["base_url"].default
    )
    seen: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        """Assert the request a reader's run would send before answering it."""
        check_embedding_request(
            request,
            url=f"{default_base}/embeddings",
            key=SENTINEL_KEY,
            model=approved["model"],
            text="hello",
        )
        seen.append(request)
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1, 0.2, 0.3]}]})

    real = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: real(**kw, transport=httpx.MockTransport(answer))
    )
    assert await provider.embed("hello") == [0.1, 0.2, 0.3]
    assert len(seen) == 1
    assert json.loads(seen[0].content)["model"] == config.embeddings.model


@pytest.mark.parametrize("ref", ["I16.ollama", "I16.openai"])
async def test_provider_spans_select_their_provider_on_the_server_route(
    ref: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Each ``provider: ...`` span is a one-member mapping and the server builds that provider."""
    found = example(ref)
    parsed = load_yaml(found.text)
    assert same_structure(parsed, found.entry.approved)
    assert list(parsed) == ["provider"]
    name = parsed["provider"]
    assert await _server_provider_class(monkeypatch, parsed, tmp_path) == PROVIDER_CLASSES[name]


async def test_the_yaml_comment_names_select_their_providers_on_the_server_route(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The providers named in the example's comment are each built through the same route."""
    body = example("R3").fence_body
    assert body.count("# or:") == 1, "the example has one '# or:' comment"
    comment = comment_after_value(body, ("embeddings", "provider"))
    match = re.fullmatch(r"or: (?P<names>.+)", comment)
    assert match is not None, f"the comment on embeddings.provider is {comment!r}, not '# or: ...'"
    names = [name.strip() for name in match["names"].split(",")]
    assert names == example("R3").entry.approved["providers_comment"]
    for name in names:
        built = await _server_provider_class(monkeypatch, {"provider": name}, tmp_path)
        assert built == PROVIDER_CLASSES[name], name


def test_the_key_reference_is_resolved_by_the_loader(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``${OPENAI_API_KEY}`` in the example is read by the loader from the environment."""
    span = example("I17.span")
    assert span.text == span.entry.approved
    key_name = span.text.removeprefix("${").removesuffix("}")
    assert key_name == "OPENAI_API_KEY"
    monkeypatch.setenv(key_name, SENTINEL_KEY)
    config = load_config(_example_yaml_for(tmp_path))
    assert config.embeddings is not None
    assert config.embeddings.api_key == SENTINEL_KEY


#: The documented server's own ``main`` (the function the ``engrava-mcp`` script runs), with one
#: observer around the call its lifespan makes to resolve the store (``_resolve_route``, the name
#: the server module holds): the provider class the resolved store holds and a hash of its key are
#: written to the file named on the command line. Nothing else is changed, so the observation is
#: of the startup path a client launches.
SERVER_PROBE = """
import hashlib
import json
import sys
from pathlib import Path

from engrava_mcp import server

report = Path(sys.argv.pop(1))
real_resolve_route = server._resolve_route


async def observed_resolve_route(*args, **kwargs):
    resolved = await real_resolve_route(*args, **kwargs)
    provider = resolved.store._embedding_provider
    key = provider._api_key
    report.write_text(json.dumps({"provider": type(provider).__name__,
                                  "key_sha256": hashlib.sha256(key.encode()).hexdigest()}))
    return resolved


server._resolve_route = observed_resolve_route
server.main()
"""


@pytest.mark.integration
def test_the_key_reference_reaches_the_provider_through_the_launch_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With the key only in the launch ``env``, the server's own startup builds the provider."""
    span = example("I17.span")
    sentence = example("I39.env").text
    assert "is read from the server's own environment" in sentence
    assert "add that variable to the client's `env` block" in sentence
    key_name = span.text.removeprefix("${").removesuffix("}")
    monkeypatch.delenv(key_name, raising=False)
    env = hermetic_env(
        tmp_path / "home",
        {example("I15a.config").text: str(_example_yaml_for(tmp_path)), key_name: SENTINEL_KEY},
    )
    assert key_name not in os.environ
    report = tmp_path / "provider.json"
    argv = [sys.executable, "-I", "-c", SERVER_PROBE, str(report)]
    with McpProcess(argv, env, tmp_path / "cwd") as process:
        assert process.initialize()["serverInfo"]["name"]
        assert process.close() == 0, process.stderr_text
    assert report.exists(), "the server's startup never resolved a store"
    assert json.loads(report.read_text(encoding="utf-8")) == {
        "provider": "OpenAICompatibleProvider",
        "key_sha256": hashlib.sha256(SENTINEL_KEY.encode()).hexdigest(),
    }


def _journal_run(tmp_path: Path, name: str, text: str) -> tuple[dict[str, object], int]:
    """Launch the server on a configuration, store one thought and verify the journal."""
    database = tmp_path / f"{name}.db"
    config = tmp_path / f"{name}.yaml"
    config.write_text(
        yaml_with_database(text, database) if text else f"database:\n  path: {database}\n",
        encoding="utf-8",
    )
    env = hermetic_env(tmp_path / f"home-{name}", {example("I15a.config").text: str(config)})
    with McpProcess(
        [resolve_in_environment("engrava-mcp", env)], env, tmp_path / f"cwd-{name}"
    ) as process:
        assert process.initialize()["serverInfo"]["name"]
        stored = process.call_tool(
            "store_thought", {"essence": "journaled", "content": "journaled"}
        )
        assert stored.get("isError") is not True, stored
        report = process.call_tool("verify_journal", {})["structuredContent"]
        assert process.close() == 0
    return report, thought_count(database)


@pytest.mark.integration
def test_the_journal_key_of_the_config_cell_turns_the_journal_on(tmp_path: Path) -> None:
    """``journal: {enabled: true}`` loads unchanged and ``verify_journal`` verifies a write.

    The cell names the journal among what only the configuration file gives. The same write with
    the key absent adds no journal entry (``verify_journal`` is offered either way).
    """
    cell = example("I15a.config.file.cell")
    assert "journal of thought and edge changes" in cell.text
    found = example("I14")
    text = yaml_text(found)
    assert load_yaml(text) == {"journal": {"enabled": True}}
    report, count = _journal_run(tmp_path, "on", text)
    assert report["status"] == "verified"
    assert report["entries_checked"] > 0  # type: ignore[operator]
    assert count == 1
    control, control_count = _journal_run(tmp_path, "off", "")
    assert control_count == 1
    assert control["status"] == "empty"
    assert control["entries_checked"] == 0


def _expiry_run(tmp_path: Path, name: str, text: str) -> dict[str, object]:
    """Launch the server on a configuration, store one thought and return the thought."""
    database = tmp_path / f"{name}.db"
    config = tmp_path / f"{name}.yaml"
    config.write_text(
        yaml_with_database(text, database) if text else f"database:\n  path: {database}\n",
        encoding="utf-8",
    )
    env = hermetic_env(tmp_path / f"home-{name}", {example("I15a.config").text: str(config)})
    with McpProcess(
        [resolve_in_environment("engrava-mcp", env)], env, tmp_path / f"cwd-{name}"
    ) as process:
        assert process.initialize()["serverInfo"]["name"]
        stored = process.call_tool("store_thought", {"essence": name, "content": name})
        assert stored.get("isError") is not True, stored
        thought = stored["structuredContent"]["thought"]
        assert process.close() == 0
    return thought  # type: ignore[no-any-return]


@pytest.mark.integration
def test_the_ttl_section_of_the_config_cell_sets_the_default_expiry_the_server_gives(
    tmp_path: Path,
) -> None:
    """The cell says the configuration file gives expiry settings: the server's store honours it.

    The server is launched on ``ENGRAVA_MCP_CONFIG`` with a ``ttl`` section and a thought stored
    through it comes back with an expiry; the same write on a configuration without the section
    comes back with none.
    """
    cell = example("I15a.config.file.cell")
    assert "expiry settings and store-hook extensions" in cell.text
    ttl = "ttl:\n  default_ttl_seconds: 60\n"
    thought = _expiry_run(tmp_path, "ttl", ttl)
    assert thought["expires_at"] is not None
    assert load_config(tmp_path / "ttl.yaml").ttl.default_ttl_seconds == 60
    assert _expiry_run(tmp_path, "plain", "")["expires_at"] is None


@pytest.mark.integration
def test_the_hooks_section_of_the_config_cell_attaches_the_hook_on_the_config_launch_only(
    tmp_path: Path,
) -> None:
    """A ``hooks.class`` in the configuration runs on the config route, not on the database one."""
    cell = example("I15a.config.file.cell")
    assert "expiry settings and store-hook extensions" in cell.text
    package = tmp_path / "package"
    for name, source in HOOKS_PACKAGE.items():
        target = package / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding="utf-8")
    database = tmp_path / "memory.db"
    config = tmp_path / "engrava.yaml"
    config.write_text(
        yaml_with_database("hooks:\n  class: my_package.hooks.MyHooks\n", database),
        encoding="utf-8",
    )
    log = tmp_path / "hooks.log"

    def run(case: str, variables: dict[str, str]) -> list[str]:
        """Launch the server once with a write and return what the hook has recorded so far."""
        env = hermetic_env(
            tmp_path / f"home-{case}",
            {"PYTHONPATH": str(package), "HOOK_LOG": str(log), **variables},
        )
        with McpProcess(
            [resolve_in_environment("engrava-mcp", env)], env, tmp_path / f"cwd-{case}"
        ) as process:
            assert process.initialize()["serverInfo"]["name"]
            stored = process.call_tool("store_thought", {"essence": case, "content": case})
            assert stored.get("isError") is not True, stored
            assert process.close() == 0
        return log.read_text(encoding="utf-8").split() if log.exists() else []

    recorded = run("config", {example("I15a.config").text: str(config)})
    assert thought_count(database) == 1
    assert len(recorded) == 1

    # The control is the database route to the same file: the write lands in it and the hook
    # records nothing more.
    assert run("control", {example("I15a.db").text: str(database)}) == recorded
    assert thought_count(database) == 2


def test_the_old_journal_text_was_not_valid_yaml() -> None:
    """The text the README used to give is refused by PyYAML, which is why it was corrected."""
    with pytest.raises(yaml.YAMLError, match="mapping values are not allowed here"):
        yaml.safe_load("journal: enabled: true")


async def test_alternatives_written_after_the_model_on_one_line_are_not_the_providers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The R3 members on one line of a flow mapping, the comment after the model, is refused."""
    flow = (
        "database:\n  path: /absolute/path/to/memory.db\n"
        "embeddings: {provider: openai-compatible, model: text-embedding-3-small, "
        '# or: ollama, sentence-transformer, huggingface\n  api_key: "${OPENAI_API_KEY}"}\n'
    )
    changed = with_fence_body("README.md", example("R3").item.key, flow)
    use_documents(monkeypatch, {"README.md": changed})
    with pytest.raises(AssertionError, match=r"the comment on embeddings\.provider is ''"):
        await test_the_yaml_comment_names_select_their_providers_on_the_server_route(
            monkeypatch, tmp_path
        )


def _request(
    body: dict[str, object], *, content_type: str = "application/json", method: str = "POST"
) -> httpx.Request:
    return httpx.Request(
        method,
        "https://api.example.invalid/v1/embeddings",
        headers={"authorization": "Bearer k", "content-type": content_type},
        content=json.dumps(body).encode(),
    )


@pytest.mark.parametrize(
    ("body", "content_type", "method", "accepted"),
    [
        ({"model": "m", "input": ["hello"]}, "application/json", "POST", True),
        ({"model": "m", "input": "hello"}, "application/json", "POST", True),
        ({"model": "m", "input": ["hello"]}, "application/json; charset=utf-8", "POST", True),
        ({"model": "m", "input": ["hello"]}, "Application/JSON", "POST", True),
        ({"model": "m", "input": ["hello"]}, "image/png", "POST", False),
        ({"model": "m", "input": ["hello"]}, "text/plain", "POST", False),
        ({"model": "m", "input": ["other"]}, "application/json", "POST", False),
        ({"model": "m", "input": ["hello", "x"]}, "application/json", "POST", False),
        ({"model": "m"}, "application/json", "POST", False),
        ({"model": "other", "input": ["hello"]}, "application/json", "POST", False),
        ({"model": "m", "input": ["hello"]}, "application/json", "GET", False),
    ],
    ids=[
        "list",
        "string",
        "charset",
        "case",
        "png",
        "text",
        "other-text",
        "two-texts",
        "no-input",
        "other-model",
        "get",
    ],
)
def test_the_embedding_stand_in_takes_what_the_api_takes_and_nothing_else(
    body: dict[str, object],
    content_type: str,
    method: str,
    accepted: bool,
) -> None:
    """A JSON request with the one text, as a list or a string, passes; anything else does not."""
    request = _request(body, content_type=content_type, method=method)
    check = lambda: check_embedding_request(  # noqa: E731
        request, url="https://api.example.invalid/v1/embeddings", key="k", model="m", text="hello"
    )
    if accepted:
        check()
    else:
        with pytest.raises(AssertionError):
            check()


def test_a_comment_that_repeats_the_placeholder_does_not_break_the_configuration_fixture(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The R3 database path followed by a comment that repeats it still becomes the case file."""
    placeholder = example("R3").entry.approved["yaml"]["database"]["path"]
    body = example("R3").fence_body.replace(
        f"path: {placeholder}", f"path: {placeholder} # replace {placeholder}", 1
    )
    assert body != example("R3").fence_body
    use_documents(
        monkeypatch, {"README.md": with_fence_body("README.md", example("R3").item.key, body)}
    )
    written = _example_yaml_for(tmp_path)
    loaded = load_yaml(written.read_text(encoding="utf-8"))
    assert loaded["database"] == {"path": str(tmp_path / "memory.db")}
    assert f"# replace {placeholder}" in written.read_text(encoding="utf-8"), "the comment stays"
    test_the_key_reference_is_resolved_by_the_loader(monkeypatch, tmp_path)


def test_the_replaced_scalar_is_quoted_so_that_any_path_is_safe(tmp_path: Path) -> None:
    """A path with a colon, a hash and a quote becomes a scalar the YAML reads back unchanged."""
    awkward = str(tmp_path / 'a: b # c "d" e.db')
    text = "database:\n  path: /placeholder # keep\nother: /placeholder\n"
    replaced = replace_scalar(text, ("database", "path"), awkward)
    assert load_yaml(replaced) == {"database": {"path": awkward}, "other": "/placeholder"}
    assert "# keep" in replaced
    with pytest.raises(AssertionError, match="not a scalar"):
        replace_scalar(text, ("database",), "x")
