"""The path redaction: a log record factory that redacts every record when it is created.

A record is redacted at creation, so what any handler writes later (including the
fallback handler, a handler added after the factory was installed, and one that
formats the traceback from ``exc_info`` itself, as the rich handler does) cannot
carry a path.  A field passed through ``extra=`` is outside this: the record factory
runs before it is set.
"""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from engrava_mcp.provider import DEBUG_ENV_VAR
from engrava_mcp.redaction import PATH_PLACEHOLDER, PathRedactor, redacting_log_records

if TYPE_CHECKING:
    from collections.abc import Iterator

#: The logger a record that names the database path comes from.
CHILD = "engrava.infrastructure.sqlite.engrava_core"

DATABASE = "/srv/secret-tenant/memory.db"
CONFIG = "/etc/secret-tenant/engrava.yaml"

#: A path with a backslash, a newline, a tab, both kinds of quote and a non-ASCII letter.
AWKWARD = "/srv/ten'ant\\x/\"mémoire\n\t.db"


@pytest.fixture(autouse=True)
def _debug_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test with the debug switch off."""
    monkeypatch.delenv(DEBUG_ENV_VAR, raising=False)


def _redactor(*paths: str) -> PathRedactor:
    redactor = PathRedactor()
    for path in paths:
        redactor.add(path)
    return redactor


def _record(message: object, *args: object) -> logging.LogRecord:
    return logging.LogRecord(CHILD, logging.INFO, __file__, 1, message, args or None, None)


def _fail(path: str) -> None:
    raise PermissionError(13, "Permission denied", path)


class _Formatting(logging.Handler):
    """A handler that formats a record the way a rich handler does.

    The traceback is rebuilt from ``record.exc_info`` by the handler itself, not read
    from the formatter's cached text.
    """

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.setFormatter(logging.Formatter("%(message)s"))
        self.texts: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        text = self.format(record)
        if record.exc_info and record.exc_info[0] is not None:
            text += "\n" + logging.Formatter().formatException(record.exc_info)
        self.texts.append(text)


@pytest.fixture
def logger(request: pytest.FixtureRequest) -> Iterator[logging.Logger]:
    """Yield a logger of its own below ``engrava``, at INFO, not propagating, with no handler."""
    log = logging.getLogger(f"{CHILD}.test.{request.node.name}")
    log.setLevel(logging.INFO)
    log.propagate = False
    log.handlers = []
    yield log
    log.handlers = []


class TestRedactRecord:
    """What the redactor does to one record."""

    def test_a_path_in_the_message_is_replaced(self) -> None:
        record = _record(f"opened {DATABASE} fine")
        _redactor(DATABASE).redact_record(record)
        assert record.getMessage() == f"opened {PATH_PLACEHOLDER} fine"

    def test_a_path_in_the_arguments_is_replaced_and_the_arguments_are_dropped(self) -> None:
        record = _record("opened %s with %s", Path(DATABASE), "NumPy")
        _redactor(DATABASE).redact_record(record)
        assert record.msg == f"opened {PATH_PLACEHOLDER} with NumPy"
        assert record.args is None

    def test_a_record_without_a_path_is_frozen_all_the_same(self) -> None:
        record = _record("nothing to hide: %s", 42)
        _redactor(DATABASE).redact_record(record)
        assert record.msg == "nothing to hide: 42"
        assert record.args is None

    def test_both_the_database_and_the_configuration_path_are_replaced(self) -> None:
        record = _record("%s and %s", DATABASE, CONFIG)
        _redactor(DATABASE, CONFIG).redact_record(record)
        assert record.msg == f"{PATH_PLACEHOLDER} and {PATH_PLACEHOLDER}"

    def test_a_relative_path_is_found_in_its_absolute_spelling_too(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.chdir(tmp_path)
        absolute = str(tmp_path / "rel.db")
        record = _record("opened %s", absolute)
        _redactor("rel.db").redact_record(record)
        assert absolute not in record.msg

    def test_nothing_is_changed_before_a_path_is_known(self) -> None:
        record = _record("opened %s", DATABASE)
        PathRedactor().redact_record(record)
        assert record.args == (DATABASE,)

    def test_the_debug_switch_leaves_the_record_untouched(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(DEBUG_ENV_VAR, "1")
        record = _record("opened %s", DATABASE)
        _redactor(DATABASE).redact_record(record)
        assert record.msg == "opened %s"
        assert record.args == (DATABASE,)

    def test_an_empty_path_is_ignored(self) -> None:
        record = _record("opened it")
        _redactor("").redact_record(record)
        assert record.msg == "opened it"

    def test_the_stack_text_is_redacted(self) -> None:
        record = _record("x")
        record.stack_info = f"Stack (most recent call last):\n  File {DATABASE}"
        _redactor(DATABASE).redact_record(record)
        assert record.stack_info is not None
        assert DATABASE not in record.stack_info

    def test_a_cached_exception_text_is_redacted(self) -> None:
        record = _record("failed")
        record.exc_text = f"PermissionError: {DATABASE}"
        _redactor(DATABASE).redact_record(record)
        assert record.exc_text == f"PermissionError: {PATH_PLACEHOLDER}"

    def test_the_traceback_is_rendered_into_text_and_exc_info_is_cleared(self) -> None:
        error = PermissionError(13, "Permission denied", DATABASE)
        record = _record("close failed")
        try:
            raise error
        except PermissionError:
            import sys

            record.exc_info = sys.exc_info()
        _redactor(DATABASE).redact_record(record)
        assert record.exc_info is None
        assert record.exc_text is not None
        assert "PermissionError" in record.exc_text
        assert DATABASE not in record.exc_text
        assert error.filename == DATABASE, "the propagating exception is not modified"

    def test_an_empty_exception_triple_is_left_alone(self) -> None:
        record = _record("x")
        record.exc_info = (None, None, None)  # type: ignore[assignment]
        _redactor(DATABASE).redact_record(record)
        assert record.exc_info == (None, None, None)
        assert record.exc_text is None


class TestSpellings:
    """A path is redacted in every form a record can write it."""

    @pytest.mark.parametrize(
        "render",
        [
            repr,
            ascii,
            json.dumps,
            lambda text: json.dumps(text, ensure_ascii=False),
            lambda text: repr(Path(text)),
        ],
        ids=["repr", "ascii", "json", "json-unicode", "Path-repr"],
    )
    def test_the_path_is_redacted_in_that_form(self, render: object) -> None:
        shown = render(AWKWARD)  # type: ignore[operator]
        record = _record("value %s", shown)
        _redactor(AWKWARD).redact_record(record)
        assert "mémoire" not in record.msg
        assert "m\\xe9moire" not in record.msg
        assert "ten" not in record.msg.replace("tenant", "") or "tenant" not in record.msg

    def test_percent_a_with_a_non_ascii_path(self) -> None:
        record = _record("opened %a", AWKWARD)
        _redactor(AWKWARD).redact_record(record)
        assert record.msg == f"opened {PATH_PLACEHOLDER}"

    def test_a_json_encoded_path_with_quotes_and_backslashes(self) -> None:
        record = _record(json.dumps({"path": AWKWARD}))
        _redactor(AWKWARD).redact_record(record)
        assert record.msg == f'{{"path": {PATH_PLACEHOLDER}}}'


class TestMalformedRecords:
    """A record that cannot render is redacted, and renders afterwards."""

    def test_the_format_string_and_every_argument_are_shown_as_text(self) -> None:
        record = _record("needs two values: %s %s", "one")
        _redactor(DATABASE).redact_record(record)
        assert record.msg == "needs two values: %s %s ['one']"
        assert record.args is None
        assert record.getMessage() == "needs two values: %s %s ['one']"

    @pytest.mark.parametrize(
        ("message", "args"),
        [
            (f"{DATABASE} wants a number: %d", (DATABASE,)),
            ("one value: %s %s", (DATABASE,)),
            ("%(x)d", ({DATABASE: DATABASE},)),
        ],
    )
    def test_nothing_names_the_path_through_a_real_handler(
        self,
        logger: logging.Logger,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
        message: str,
        args: tuple[object, ...],
    ) -> None:
        monkeypatch.setattr(logging, "raiseExceptions", True)
        stream = io.StringIO()
        logger.addHandler(logging.StreamHandler(stream))
        with redacting_log_records(_redactor(DATABASE)):
            logger.info(message, *args)
        assert PATH_PLACEHOLDER in stream.getvalue()
        assert DATABASE not in stream.getvalue()
        assert capsys.readouterr().err == ""

    def test_an_unused_mapping_key_does_not_survive_a_later_formatter_failure(
        self, logger: logging.Logger
    ) -> None:
        # The key is never used by the message, so rendering succeeds; a formatter that
        # fails later (here one that reads the arguments) must not find it.
        seen: list[object] = []

        class _Reader(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                seen.append(record.args)

        logger.addHandler(_Reader())
        with redacting_log_records(_redactor(DATABASE)):
            logger.info("fixed text %(used)s", {"used": 1, DATABASE: "unused"})
        assert seen == [None]

    def test_with_debug_on_the_handlers_error_report_is_unchanged(
        self,
        logger: logging.Logger,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(DEBUG_ENV_VAR, "1")
        monkeypatch.setattr(logging, "raiseExceptions", True)
        logger.handlers[:] = [logging.StreamHandler(io.StringIO())]
        with redacting_log_records(_redactor(DATABASE)):
            logger.info("wants a number: %d", DATABASE)
        assert DATABASE in capsys.readouterr().err

    def test_arguments_of_another_kind_are_shown_by_repr(self) -> None:
        record = _record("%d")
        record.args = f"x{DATABASE}"  # type: ignore[assignment]
        _redactor(DATABASE).redact_record(record)
        assert DATABASE not in record.msg
        assert record.args is None

    def test_an_argument_that_cannot_be_shown_is_replaced_by_a_placeholder(self) -> None:
        record = _record("%d", _Unrepresentable())
        _redactor(DATABASE).redact_record(record)
        assert record.msg == "%d [<unprintable>]"


class _Unrepresentable:
    """A value whose repr raises."""

    def __repr__(self) -> str:
        msg = "no repr"
        raise TypeError(msg)


class _Unprintable:
    """A message object that cannot be turned into text, and whose repr names a path."""

    def __str__(self) -> str:
        msg = "no text"
        raise TypeError(msg)

    def __repr__(self) -> str:
        return f"<message about {DATABASE}>"


class _Opaque:
    """A message object that can be shown by neither str nor repr."""

    def __str__(self) -> str:
        msg = "no text"
        raise TypeError(msg)

    __repr__ = __str__


class _Shifting:
    """A message object whose text is the path once and something else afterwards."""

    def __init__(self) -> None:
        self.calls = 0

    def __str__(self) -> str:
        self.calls += 1
        return f"opened {DATABASE}" if self.calls == 1 else "opened elsewhere"


class TestUnusualMessages:
    """A message that is not an ordinary string."""

    def test_an_unprintable_message_is_written_from_its_redacted_repr(
        self, logger: logging.Logger
    ) -> None:
        handler = _Formatting()
        logger.addHandler(handler)
        with redacting_log_records(_redactor(DATABASE)):
            logger.info(_Unprintable())
        assert handler.texts == [f"<message about {PATH_PLACEHOLDER}>"]

    def test_a_message_with_neither_str_nor_repr_gets_the_placeholder(self) -> None:
        record = logging.LogRecord(CHILD, logging.INFO, __file__, 1, _Opaque(), None, None)
        _redactor(DATABASE).redact_record(record)
        assert record.msg == "<unprintable>"

    def test_a_message_whose_text_changes_between_calls_is_frozen(
        self, logger: logging.Logger
    ) -> None:
        # The first rendering names the path; a handler rendering again would get other
        # text.  The text is rendered once and frozen, so every handler sees the same.
        first, second = _Formatting(), _Formatting()
        logger.addHandler(first)
        logger.addHandler(second)
        with redacting_log_records(_redactor(DATABASE)):
            logger.info(_Shifting())
        assert first.texts == second.texts == [f"opened {PATH_PLACEHOLDER}"]


class TestTheFactory:
    """The record factory reaches every record, whichever handler writes it."""

    def test_a_traceback_rebuilt_by_the_handler_from_exc_info_names_no_path(
        self, logger: logging.Logger
    ) -> None:
        handler = _Formatting()
        logger.addHandler(handler)
        with redacting_log_records(_redactor(DATABASE)):
            try:
                _fail(DATABASE)
            except PermissionError:
                logger.warning("close failed", exc_info=True)
        (text,) = handler.texts
        assert "PermissionError" in text
        assert DATABASE not in text

    def test_a_handler_added_after_entry_is_covered(self, logger: logging.Logger) -> None:
        with redacting_log_records(_redactor(DATABASE)):
            late = _Formatting()
            logger.addHandler(late)
            logger.info("opened %s", DATABASE)
        assert late.texts == [f"opened {PATH_PLACEHOLDER}"]

    def test_the_fallback_handler_is_covered(
        self, capsys: pytest.CaptureFixture[str], logger: logging.Logger
    ) -> None:
        logger.handlers.clear()
        with redacting_log_records(_redactor(DATABASE)):
            logger.warning("opened %s", DATABASE)
        assert capsys.readouterr().err == f"opened {PATH_PLACEHOLDER}\n"

    def test_with_debug_on_records_are_untouched(
        self, logger: logging.Logger, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(DEBUG_ENV_VAR, "1")
        handler = _Formatting()
        logger.addHandler(handler)
        with redacting_log_records(_redactor(DATABASE)):
            logger.info("opened %s", DATABASE)
        assert handler.texts == [f"opened {DATABASE}"]

    def test_the_previous_factory_is_restored_after_the_block(self) -> None:
        before = logging.getLogRecordFactory()
        with redacting_log_records(_redactor(DATABASE)):
            assert logging.getLogRecordFactory() is not before
        assert logging.getLogRecordFactory() is before

    def test_the_previous_factory_is_restored_when_an_exception_leaves_the_block(self) -> None:
        before = logging.getLogRecordFactory()
        with pytest.raises(RuntimeError), redacting_log_records(_redactor(DATABASE)):
            raise RuntimeError
        assert logging.getLogRecordFactory() is before

    def test_a_factory_installed_before_is_called_and_kept(self, logger: logging.Logger) -> None:
        built: list[str] = []
        original = logging.getLogRecordFactory()

        def custom(*args: object, **kwargs: object) -> logging.LogRecord:
            record = original(*args, **kwargs)  # type: ignore[arg-type]
            built.append(record.msg)
            return record

        logging.setLogRecordFactory(custom)
        try:
            with redacting_log_records(_redactor(DATABASE)):
                logger.info("opened %s", DATABASE)
            assert logging.getLogRecordFactory() is custom
        finally:
            logging.setLogRecordFactory(original)
        assert built == ["opened %s"]


class TestEveryTextField:
    """A path in any text field of a record is redacted, not only in the message."""

    FORMAT = "%(pathname)s|%(filename)s|%(name)s|%(funcName)s|%(message)s"

    def _record(self) -> logging.LogRecord:
        record = logging.LogRecord(DATABASE, logging.INFO, DATABASE, 1, "hello", None, None)
        record.filename = DATABASE
        record.funcName = f"run {DATABASE}"
        record.args_kept = 5  # type: ignore[attr-defined]
        return record

    def test_the_formatted_line_names_no_path(self) -> None:
        record = self._record()
        _redactor(DATABASE).redact_record(record)
        line = logging.Formatter(self.FORMAT).format(record)
        assert DATABASE not in line
        assert line.count(PATH_PLACEHOLDER) == 4

    def test_fields_that_are_not_text_are_left_alone(self) -> None:
        record = self._record()
        _redactor(DATABASE).redact_record(record)
        assert record.lineno == 1
        assert record.levelno == logging.INFO
        assert record.args_kept == 5  # type: ignore[attr-defined]

    def test_with_debug_on_the_fields_are_unchanged(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(DEBUG_ENV_VAR, "1")
        record = self._record()
        _redactor(DATABASE).redact_record(record)
        line = logging.Formatter(self.FORMAT).format(record)
        assert line.startswith(f"{DATABASE}|{DATABASE}|{DATABASE}|")
