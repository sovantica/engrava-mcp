"""The journal integrity check: ``verify_journal``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from engrava import SqliteEngravaCore

#: What the check cannot cover, listed in every response. Each string is a limit
#: of the check itself, true whether or not the journal holds such entries:
#: a chain cannot show that its newest entries are still there or that every hash
#: was recomputed; entries in the earlier hash format (written before engrava
#: 0.8.0) do not bind their identifiers, timestamps, field boundaries or the exact
#: stored text of the change; and the check covers the whole journal as recorded
#: when it starts, so an entry added while it runs is left to the next call.
JOURNAL_NOT_CHECKED = (
    "entries removed from the end of the journal",
    "a journal rewritten with every hash recomputed",
    (
        "entries in the earlier hash format: their identifiers, timestamps, "
        "field boundaries and exact stored text"
    ),
    "entries added while the check runs",
)


async def verify_journal_impl(store: SqliteEngravaCore) -> dict[str, Any]:
    """Verify the journal's hash chain and report what was and was not checked.

    The store's check reads the whole journal as recorded when it starts, one
    hash per entry, whether or not journaling is currently enabled.  This wrapper
    applies no bound of its own and asks for the whole check (a check of a prefix
    would report "verified" for a journal it had not read); engrava checks up to
    the highest sequence present when it starts, so an entry added while it runs
    is left to the next call.

    Args:
        store: The read-write store whose journal to verify.

    Returns:
        A dict with ``status`` (``broken`` whenever the store says the chain is
        not valid, even when no entry was checked; ``empty`` when it is valid and
        no entry was checked; otherwise ``verified``), ``entries_checked``,
        ``legacy_entries`` (the store's count of entries accepted in the earlier
        hash format), ``first_invalid_sequence`` and ``error`` (both ``None``
        unless the chain is broken; ``error`` is a fixed sentence naming the
        sequence when there is one, never the store's own text, which can echo
        stored values), and ``not_checked``, always the same four limits.

    """
    result = await store.verify_journal()
    if not result.valid:
        status = "broken"
    elif result.entries_checked == 0:
        status = "empty"
    else:
        status = "verified"
    error = None
    if status == "broken":
        where = (
            ""
            if result.first_invalid_sequence is None
            else f" at sequence {result.first_invalid_sequence}"
        )
        error = (
            f"The hash chain of the journal is broken{where}: an entry does not match "
            "its recorded hash or its link to the entry before it, or cannot be read."
        )
    return {
        "status": status,
        "entries_checked": result.entries_checked,
        "legacy_entries": result.legacy_entries,
        "first_invalid_sequence": result.first_invalid_sequence,
        "error": error,
        "not_checked": list(JOURNAL_NOT_CHECKED),
    }
