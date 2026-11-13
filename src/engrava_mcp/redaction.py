"""Keeps the database and configuration paths out of this process's log output.

The startup summary withholds both paths unless the debug switch is set (see
:mod:`engrava_mcp.config`), because a path can carry a secret.  engrava itself
logs the database path in some records (for instance, the line it writes when a
read-only open falls back from a sqlite-vec index to NumPy), and this server
runs at ``INFO``, so :class:`PathRedactor` closes that gap: it replaces each path
it was told with a fixed placeholder.

**Where it sits.**  A record is redacted when it is created, by a log record
factory installed for the server's lifespan (:func:`redacting_log_records`).  That
covers every record the process creates, whichever handler writes it later, the
fallback handler and handlers added after the factory was installed included, and
the text a handler writes cannot change after the redaction: the message is
rendered once and frozen (its arguments are dropped), and a traceback is rendered
once into ``exc_text`` with ``exc_info`` cleared, so a handler that rebuilds the
traceback from ``exc_info`` has nothing to rebuild.  The exception object itself
is untouched and keeps propagating.

**Opt-in.**  The factory is process-wide, so it is installed only when asked: the
command-line entry point installs it itself and hands its redactor to ``build_server``
(``log_redactor``); a direct caller can ask ``build_server`` to install one for the
lifespan (``redact_log_paths``).  An application that embeds the server owns its
logging and gets no factory: its records are left as created.

**When it is installed.**  ``main`` installs the factory before anything is built and
keeps it until it returns, with the paths the environment names (``ENGRAVA_DB_PATH``
and ``ENGRAVA_MCP_CONFIG``), so the SDK's construction, the event loop's startup and
the lifespan are covered.  The database path a YAML configuration names is known only
after that file is parsed, so a record created before then cannot be matched against
it.  engrava's configuration loading logs no path, so only metadata that happens to
equal that path (a source file's ``pathname``, say) could be affected.

**Limit.**  The message, the traceback, the stack and every other text field the
factory sees (``name``, ``pathname``, ``filename``, ``funcName`` and the rest) are
redacted.  A field passed through ``extra=`` is set on the record after the factory
returns, so it is not; nothing in engrava, engrava-mcp or the MCP SDK passes a path
that way.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from engrava_mcp.provider import _debug_enabled

if TYPE_CHECKING:
    from collections.abc import Iterator

#: What replaces a path in a redacted record.
PATH_PLACEHOLDER = "<path withheld>"


def _spellings(path: str) -> set[str]:
    """Return the ways a log line can spell ``path``.

    A record names a path as it was given (relative or absolute) or as the
    library resolved it, so all of them are redacted.

    Args:
        path: The path as this server received it.

    Returns:
        The path as given, as a ``Path`` renders it, and in absolute and fully
        resolved form; and each of those as ``repr``, ``ascii`` and ``json.dumps``
        write it, with and without the quotes.  That is how an ``OSError`` message,
        a ``%r`` or ``%a`` argument, the ``repr`` of a ``Path`` and a JSON log line
        carry a path whose backslashes, newlines, tabs, quotes or non-ASCII
        characters are escaped.

    """
    given = Path(os.fspath(path))
    plain = {path, str(given), str(given.absolute()), str(given.resolve())}
    quoted = {
        form
        for text in plain
        for form in (
            repr(text),
            ascii(text),
            json.dumps(text),
            json.dumps(text, ensure_ascii=False),
        )
    }
    return plain | quoted | {form[1:-1] for form in quoted}


#: Written where a value cannot be turned into text at all.
_UNPRINTABLE = "<unprintable>"


def _safe_repr(value: object) -> str:
    """Return ``repr(value)``, or a fixed placeholder when that raises.

    Args:
        value: Any object.

    Returns:
        Its ``repr``.

    """
    try:
        return repr(value)
    except Exception:  # noqa: BLE001 - a value that cannot be shown is shown as a placeholder
        return _UNPRINTABLE


def _safe_text(value: object) -> str:
    """Return ``str(value)``, else its safe ``repr``.

    Args:
        value: Any object.

    Returns:
        Its text.

    """
    try:
        return str(value)
    except Exception:  # noqa: BLE001 - fall back to the repr, which has its own fallback
        return _safe_repr(value)


def _unrendered_text(record: logging.LogRecord) -> str:
    """Return what can be shown of a record whose message cannot be rendered.

    Args:
        record: The record.

    Returns:
        The format string, followed when there are arguments by the ``repr`` of each (key
        and value of a mapping), each taken safely, as one string.

    """
    args = record.args
    if not args:
        return _safe_text(record.msg)
    if isinstance(args, tuple):
        shown = ", ".join(_safe_repr(arg) for arg in args)
    elif isinstance(args, Mapping):
        shown = ", ".join(f"{_safe_repr(k)}: {_safe_repr(v)}" for k, v in args.items())
    else:
        shown = _safe_repr(args)
    return f"{_safe_text(record.msg)} [{shown}]"


class PathRedactor:
    """Replaces known paths in log records with a placeholder.

    With :data:`~engrava_mcp.provider.DEBUG_ENV_VAR` set, records are left
    untouched.  The paths are not known when the redactor is built (the
    configured database path is read from a file at startup), so :meth:`add`
    tells it each one as it becomes known.
    """

    def __init__(self) -> None:
        self._paths: set[str] = set()

    def add(self, path: str) -> None:
        """Start redacting ``path``, in every spelling a record can use.

        Args:
            path: A database or configuration path.  An empty string is ignored.

        """
        if path:
            self._paths |= _spellings(path)

    def redact_record(self, record: logging.LogRecord) -> None:
        """Redact a freshly created record in place, unless debug is on or no path is known.

        The message is rendered once (or, when it cannot be rendered, the format
        string followed by the ``repr`` of the arguments, see
        :func:`_unrendered_text`), redacted, and frozen as the record's message
        with no arguments, so nothing in the arguments (values, mapping keys)
        survives beside it and the text cannot change later.  A traceback is
        rendered once, redacted into ``exc_text``, and ``exc_info`` is cleared, so
        a handler that formats the traceback itself finds none to format.  The
        stack text is redacted.

        Args:
            record: The record just created.

        """
        if not self._paths or _debug_enabled():
            return
        try:
            text = record.getMessage()
        except Exception:  # noqa: BLE001 - a record that cannot render is shown as its parts
            text = _unrendered_text(record)
        record.msg = self._redact(text)
        record.args = None
        if record.exc_info and record.exc_info[0] is not None:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
            record.exc_info = None
        if record.exc_text:
            record.exc_text = self._redact(record.exc_text)
        if record.stack_info:
            record.stack_info = self._redact(record.stack_info)
        # Every other text field the record carries (pathname, filename, module, name,
        # funcName, threadName, processName, taskName, ...) can hold a path too, for
        # instance a logger named after a file or code run from one.
        for key, value in list(vars(record).items()):
            if isinstance(value, str):
                redacted = self._redact(value)
                if redacted != value:
                    setattr(record, key, redacted)

    def _redact(self, text: str) -> str:
        """Replace every known path in ``text``, longest spelling first.

        Args:
            text: The text to redact.

        Returns:
            ``text`` with each path replaced by :data:`PATH_PLACEHOLDER`.

        """
        for path in sorted(self._paths, key=len, reverse=True):
            text = text.replace(path, PATH_PLACEHOLDER)
        return text


@contextlib.contextmanager
def redacting_log_records(redactor: PathRedactor) -> Iterator[None]:
    """Redact every log record the process creates, for a block.

    Installs a log record factory that builds each record with the factory in place
    and then redacts it (:meth:`PathRedactor.redact_record`).  The previous factory
    is put back exactly when the block ends, whether or not an exception leaves it.

    Args:
        redactor: The redactor to apply.

    Yields:
        Nothing.

    """
    previous = logging.getLogRecordFactory()

    def factory(*args: Any, **kwargs: Any) -> logging.LogRecord:  # noqa: ANN401 - the factory signature
        record = previous(*args, **kwargs)
        redactor.redact_record(record)
        return record

    logging.setLogRecordFactory(factory)
    try:
        yield
    finally:
        logging.setLogRecordFactory(previous)
