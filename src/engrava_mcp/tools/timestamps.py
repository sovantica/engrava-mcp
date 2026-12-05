"""The check of a timestamp argument, before it reaches the store."""

from __future__ import annotations

import datetime

from mcp.server.mcpserver.exceptions import ToolError

#: The refusal for a ``valid_until`` that is not an ISO-8601 timestamp.
MALFORMED_VALID_UNTIL_MESSAGE = (
    "valid_until must be an ISO-8601 timestamp, for example '2026-07-20T14:30:00Z'. "
    "A value without an offset is read as UTC."
)

#: The refusal for a ``valid_until`` that is a timestamp but names an instant with no
#: UTC form inside the supported date range (an offset pushes it past year 1 or 9999).
NO_UTC_FORM_VALID_UNTIL_MESSAGE = (
    "valid_until is an ISO-8601 timestamp, but its instant has no UTC form within the "
    "supported range of years 1 to 9999. Use a time further from those limits."
)


def parse_valid_until(value: str) -> datetime.datetime:
    """Check a ``valid_until`` argument and return its instant in UTC.

    This repeats engrava's own algorithm, because engrava's validator is private and
    this package may not import it: ``datetime.fromisoformat``, a naive value given
    UTC, an aware value converted to UTC. So it accepts exactly what engrava's
    records accept, which a test pins on both sides of the range limits. A
    ``ValueError`` is a malformed value. An ``OverflowError`` is a valid value whose
    UTC conversion falls outside the ``datetime`` range, such as
    ``0001-01-01T00:00:00+01:00``. Each gets its own message, which names the
    argument and does not repeat the value.

    The tools pass engrava the caller's own string, not the instant returned here, so
    the stored value is engrava's own canonical form. The instant is for comparing
    with what the store holds.

    Args:
        value: The caller's timestamp.

    Returns:
        The instant, timezone-aware, in UTC.

    Raises:
        ToolError: With :data:`MALFORMED_VALID_UNTIL_MESSAGE` or
            :data:`NO_UTC_FORM_VALID_UNTIL_MESSAGE`.

    """
    try:
        parsed = datetime.datetime.fromisoformat(value)
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=datetime.UTC)
        return parsed.astimezone(datetime.UTC)
    except OverflowError as exc:
        raise ToolError(NO_UTC_FORM_VALID_UNTIL_MESSAGE) from exc
    except ValueError as exc:
        raise ToolError(MALFORMED_VALID_UNTIL_MESSAGE) from exc
