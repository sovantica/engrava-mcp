"""Tests for the engrava compatibility helpers."""

from __future__ import annotations

import importlib.metadata
import warnings

import pytest

from engrava_mcp._compat import (
    ENGRAVA_SUPPORTED_RANGE,
    MCP_SUPPORTED_RANGE,
    EngravaVersionWarning,
    _parse_major_minor,
    incompatible_engrava_message,
    warn_if_engrava_out_of_range,
)


class TestIncompatibleEngravaMessage:
    """The hard-incompatibility message names the package actually missing.

    Real ``ImportError`` / ``ModuleNotFoundError`` instances raised by a
    failed ``import`` or ``from ... import ...`` statement carry a ``.name``
    naming the dotted module Python was importing from (``from engrava
    import NoSuchSymbol`` raises with ``.name == "engrava"``; ``import
    nonexistent_pkg`` raises with ``.name == "nonexistent_pkg"``), so each
    case here constructs the exception the same way. A bare
    ``ImportError(message)`` also carries ``.name``, but it is ``None`` --
    the case :func:`incompatible_engrava_message`'s generic branch handles
    below.
    """

    def test_engrava_named_failure_keeps_the_engrava_wording(self) -> None:
        original = ImportError(
            "cannot import name 'SqliteEngravaCore' from 'engrava'", name="engrava"
        )
        message = incompatible_engrava_message(original)

        assert "engrava" in message
        assert ENGRAVA_SUPPORTED_RANGE in message
        assert ">=0.8,<0.9" in message
        assert str(original) in message
        assert "Reinstall" in message
        assert "align" in message.lower()

    def test_engrava_submodule_failure_also_keeps_the_engrava_wording(self) -> None:
        # A failure inside engrava's own package tree (not its top-level
        # __init__) carries a dotted submodule name -- still engrava's fault.
        original = ImportError(
            "cannot import name 'Foo' from 'engrava.domain.exceptions'",
            name="engrava.domain.exceptions",
        )
        message = incompatible_engrava_message(original)

        assert ENGRAVA_SUPPORTED_RANGE in message
        assert "mcp SDK" not in message
        assert MCP_SUPPORTED_RANGE not in message

    def test_missing_mcp_is_blamed_on_mcp_not_engrava(self) -> None:
        original = ModuleNotFoundError("No module named 'mcp'", name="mcp")
        message = incompatible_engrava_message(original)

        assert "mcp" in message
        assert MCP_SUPPORTED_RANGE in message
        assert str(original) in message
        assert "engrava public API" not in message
        assert ENGRAVA_SUPPORTED_RANGE not in message

    def test_missing_mcp_submodule_is_also_blamed_on_mcp(self) -> None:
        # An incompatible (but installed) mcp whose internal shape changed --
        # the failure surfaces from a submodule, not the top-level package.
        original = ImportError(
            "cannot import name 'MCPServer' from 'mcp.server.mcpserver'",
            name="mcp.server.mcpserver",
        )
        message = incompatible_engrava_message(original)

        assert "mcp" in message
        assert MCP_SUPPORTED_RANGE in message
        assert "engrava public API" not in message

    def test_a_different_missing_package_is_named_and_not_blamed_on_engrava(self) -> None:
        original = ModuleNotFoundError("No module named 'aiosqlite'", name="aiosqlite")
        message = incompatible_engrava_message(original)

        assert "aiosqlite" in message
        assert str(original) in message
        assert "engrava public API" not in message
        assert "mcp SDK" not in message
        assert "Reinstall" in message
        # pyproject declares version ranges and lower bounds, not a pinned set.
        assert "pinned" not in message
        assert "declares" in message

    def test_unattributed_import_error_does_not_blame_engrava(self) -> None:
        # A plain ImportError the import machinery did not attribute to any
        # module (.name is None) must not default to blaming engrava.
        message = incompatible_engrava_message(ImportError("boom"))

        assert "engrava public API" not in message
        assert "Reinstall" in message
        assert "align" in message.lower()
        assert "boom" in message


class TestWarnIfEngravaOutOfRange:
    """The startup version check is a soft warning, never a hard failure."""

    @pytest.mark.parametrize("version", ["0.6.0", "0.7.2", "0.9.0", "1.0.0"])
    def test_out_of_range_version_warns(
        self, monkeypatch: pytest.MonkeyPatch, version: str
    ) -> None:
        monkeypatch.setattr(importlib.metadata, "version", lambda _name: version)

        with pytest.warns(EngravaVersionWarning, match=version):
            warn_if_engrava_out_of_range()

    @pytest.mark.parametrize("version", ["0.8.0", "0.8.1", "0.8.99"])
    def test_in_range_version_does_not_warn(
        self, monkeypatch: pytest.MonkeyPatch, version: str
    ) -> None:
        monkeypatch.setattr(importlib.metadata, "version", lambda _name: version)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            warn_if_engrava_out_of_range()

    def test_out_of_range_warning_does_not_raise(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(importlib.metadata, "version", lambda _name: "0.4.0")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            warn_if_engrava_out_of_range()  # must return, never raise

    def test_missing_metadata_is_silent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def _raise(_name: str) -> str:
            msg = "engrava"
            raise importlib.metadata.PackageNotFoundError(msg)

        monkeypatch.setattr(importlib.metadata, "version", _raise)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            warn_if_engrava_out_of_range()

    @pytest.mark.parametrize("version", ["dev", "0", "garbage", "x.y.z", "0.x", "0."])
    def test_unparseable_version_is_silent(
        self, monkeypatch: pytest.MonkeyPatch, version: str
    ) -> None:
        monkeypatch.setattr(importlib.metadata, "version", lambda _name: version)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            warn_if_engrava_out_of_range()

    def test_pre_release_minor_suffix_is_handled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # A "0.9rc1" pre-release is still out of range (minor 9 >= 9).
        monkeypatch.setattr(importlib.metadata, "version", lambda _name: "0.9rc1")

        with pytest.warns(EngravaVersionWarning):
            warn_if_engrava_out_of_range()

    @pytest.mark.parametrize("version", ["0.8rc1", "0.8a1", "0.8.dev1", "0.8b2.post1"])
    def test_in_range_pre_release_does_not_warn(
        self, monkeypatch: pytest.MonkeyPatch, version: str
    ) -> None:
        # A pre-release of an in-range minor is what an editable or source install
        # reports; it must not look like an incompatible engrava.
        monkeypatch.setattr(importlib.metadata, "version", lambda _name: version)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            warn_if_engrava_out_of_range()


class TestParseMajorMinor:
    """The leading major.minor pair stops at the first non-digit of the minor segment."""

    @pytest.mark.parametrize(
        ("version", "expected"),
        [
            ("0.8rc1", (0, 8)),
            ("0.8a1", (0, 8)),
            ("0.8.dev1", (0, 8)),
            ("0.8.1", (0, 8)),
            ("0.10rc2", (0, 10)),
        ],
    )
    def test_minor_stops_at_the_first_non_digit(
        self, version: str, expected: tuple[int, int]
    ) -> None:
        assert _parse_major_minor(version) == expected
