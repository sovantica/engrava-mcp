"""The journal integrity check: ``verify_journal``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from engrava import SqliteEngravaCore

#: What no verification of the hash chain can cover, listed in every response.
#: An entry's hash is computed from its sequence number, mutation type, target,
#: recorded change and the hash of the entry before it, joined with a separator
#: that is not escaped, so text moved from one field into the next is not found.
#: It does not cover the entry's identifier or timestamp, and a chain cannot show
#: that its newest entries are still there. The contract fixes the list at these two
#: strings; the identifier is stated in the tool description and the README instead.
JOURNAL_NOT_CHECKED = (
    "entries removed from the end of the journal",
    "entry timestamps",
)


async def verify_journal_impl(store: SqliteEngravaCore) -> dict[str, Any]:
    """Verify the journal's hash chain and report what was and was not checked.

    The store's check reads the whole recorded chain, one hash per entry,
    whether or not journaling is currently enabled.  No bound is applied: a
    check of a prefix would report "verified" for a journal it had not read.

    Args:
        store: The read-write store whose journal to verify.

    Returns:
        A dict with ``status`` (``empty`` when no entry was checked, whatever
        the store says about validity; otherwise ``verified`` or ``broken``),
        ``entries_checked``, ``first_invalid_sequence`` and ``error`` (both
        ``None`` unless the chain is broken; ``error`` is a fixed sentence naming
        the sequence, never the store's own text, which can echo stored values), and
        ``not_checked``, always the same two limits.

    """
    result = await store.verify_journal()
    if result.entries_checked == 0:
        status = "empty"
    elif result.valid:
        status = "verified"
    else:
        status = "broken"
    error = None
    if status == "broken":
        where = (
            ""
            if result.first_invalid_sequence is None
            else f" at sequence {result.first_invalid_sequence}"
        )
        error = (
            f"The hash chain of the journal is broken{where}: an entry does not match "
            "its recorded hash or its link to the entry before it."
        )
    return {
        "status": status,
        "entries_checked": result.entries_checked,
        "first_invalid_sequence": result.first_invalid_sequence,
        "error": error,
        "not_checked": list(JOURNAL_NOT_CHECKED),
    }
