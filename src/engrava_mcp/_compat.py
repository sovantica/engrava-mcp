"""Engrava compatibility helpers for the MCP server.

The server consumes engrava's PUBLIC API. Two compatibility concerns live
here so they are unit-testable in isolation from the import machinery and
the running server:

* :func:`incompatible_engrava_message` builds the actionable message the
  package raises when a dependency it needs cannot be imported at all (a
  hard, fatal incompatibility caught in :mod:`engrava_mcp`'s ``__init__``).
* :func:`warn_if_engrava_out_of_range` emits a soft, non-fatal warning at
  startup when the *installed* engrava version falls outside the range this
  server is tested against. It never raises: an editable or source-checkout
  engrava can report a version number older than the API it provides, so a
  number outside the range does not prove an incompatibility, and the
  install-time dependency range is the real gate.
"""

from __future__ import annotations

import importlib.metadata
import warnings

#: Lowest engrava version (inclusive) this server is tested against.
#: Keep in sync with the ``engrava>=0.8,<0.9`` requirement in ``pyproject.toml``.
ENGRAVA_MIN_VERSION = (0, 8)

#: Lowest engrava version (exclusive) that is out of range — the next minor.
#: Keep in sync with the ``engrava>=0.8,<0.9`` requirement in ``pyproject.toml``.
ENGRAVA_MAX_VERSION_EXCLUSIVE = (0, 9)

#: Human-readable supported range, used in user-facing messages. Keep in sync
#: with the ``engrava>=0.8,<0.9`` requirement in ``pyproject.toml``.
ENGRAVA_SUPPORTED_RANGE = ">=0.8,<0.9"

#: Human-readable supported range for the ``mcp`` SDK, used in user-facing
#: messages. Keep in sync with the ``mcp>=2.2,<3`` requirement in
#: ``pyproject.toml``.
MCP_SUPPORTED_RANGE = ">=2.2,<3"


class EngravaVersionWarning(UserWarning):
    """Warn that the installed engrava version is outside the tested range.

    Emitted by :func:`warn_if_engrava_out_of_range` at server startup. It is
    a warning, never an error: behaviour with an untested engrava version is
    unverified rather than known-broken.
    """


def incompatible_engrava_message(exc: BaseException) -> str:
    """Build the actionable message for an import failure in ``engrava_mcp``'s ``__init__``.

    ``__init__`` imports :mod:`engrava_mcp._preflight`, which repeats the
    import block of :mod:`engrava_mcp.server` and so transitively imports
    every package this server depends on (``engrava``, the ``mcp`` SDK,
    ``aiosqlite``, ``pydantic``, ...), so an ``ImportError`` raised anywhere
    in that chain is not necessarily ``engrava``'s fault -- the
    actually-missing or -incompatible package can be a different one (most
    commonly the ``mcp`` SDK). This reads the
    standard library's own ``ImportError.name`` -- the dotted name of the
    module Python was importing from when the failure occurred -- and names
    that package:

    * ``exc.name`` is ``"engrava"`` (or a dotted ``"engrava.*"`` submodule):
      the failure is inside engrava's own package tree -- for example a
      public symbol this server imports no longer exists there. Uses the
      engrava-specific wording below, since ``exc.name`` already confirms
      engrava is the actual cause.
    * ``exc.name`` is ``"mcp"`` (or a dotted ``"mcp.*"`` submodule): the
      ``mcp`` SDK is missing or an incompatible version is installed.
      Blamed on ``mcp``, never on engrava.
    * Any other name (a different dependency), or no name at all (a plain
      ``ImportError`` the import machinery did not attribute to a module):
      names the actual package when known, without guessing a cause this
      function cannot confirm.

    Args:
        exc: The original import-time exception to quote in the message.
            Read via ``getattr(exc, "name", None)`` rather than assuming an
            ``ImportError``/``ModuleNotFoundError`` shape, so a differently
            shaped exception still gets the generic branch instead of an
            ``AttributeError``.

    Returns:
        An actionable, single-string error message.

    """
    missing = getattr(exc, "name", None)
    if missing == "engrava" or (missing is not None and missing.startswith("engrava.")):
        return (
            "engrava-mcp could not load the engrava public API it depends on. "
            "This usually means an incompatible 'engrava' is installed — engrava-mcp "
            f"requires engrava {ENGRAVA_SUPPORTED_RANGE}. Reinstall engrava-mcp "
            "(which pulls a compatible engrava) or align your engrava version. "
            f"Original import error: {exc}"
        )
    if missing == "mcp" or (missing is not None and missing.startswith("mcp.")):
        return (
            "engrava-mcp could not load the mcp SDK it depends on. "
            "This usually means an incompatible 'mcp' is installed — engrava-mcp "
            f"requires mcp {MCP_SUPPORTED_RANGE}. Reinstall engrava-mcp "
            "(which pulls a compatible mcp) or align your mcp version. "
            f"Original import error: {exc}"
        )
    package = f"'{missing}'" if missing else "a required package"
    return (
        f"engrava-mcp could not load {package}, which it depends on. "
        "Reinstall engrava-mcp (which pulls the dependencies it declares, within "
        "their supported ranges) or align your environment with those ranges. "
        f"Original import error: {exc}"
    )


def _parse_major_minor(version: str) -> tuple[int, int] | None:
    """Parse the leading ``major.minor`` pair from a version string.

    Args:
        version: A version string, e.g. ``"0.5.2"`` or ``"0.6.0rc1"``.

    Returns:
        The ``(major, minor)`` tuple, or ``None`` if it cannot be parsed.

    """
    parts = version.split(".")
    if len(parts) < 2:  # noqa: PLR2004 - a version needs at least major.minor
        return None
    try:
        major = int(parts[0])
    except ValueError:
        return None
    # Strip any pre-release/build suffix on the minor segment (e.g. "6rc1").
    minor_digits = ""
    for char in parts[1]:
        if not char.isdigit():
            break
        minor_digits += char
    if not minor_digits:
        return None
    return (major, int(minor_digits))


def warn_if_engrava_out_of_range() -> None:
    """Warn if the installed engrava version is outside the tested range.

    Reads the installed engrava version via :func:`importlib.metadata.version`
    and, if its ``major.minor`` is outside the supported range
    (:data:`ENGRAVA_SUPPORTED_RANGE`), emits an :class:`EngravaVersionWarning`.
    It never raises. An out-of-range version warns; a missing distribution or
    an unparseable version returns silently, without a warning. Call this
    once at startup, not at module import, to avoid noise on every
    ``import engrava_mcp``.
    """
    try:
        installed = importlib.metadata.version("engrava")
    except importlib.metadata.PackageNotFoundError:
        # No distribution metadata (unusual in practice). The install-time
        # dependency range is the real gate; stay silent rather than warn on a
        # missing-metadata edge that does not imply incompatibility.
        return

    parsed = _parse_major_minor(installed)
    if parsed is None:
        return

    if not (ENGRAVA_MIN_VERSION <= parsed < ENGRAVA_MAX_VERSION_EXCLUSIVE):
        warnings.warn(
            f"Installed engrava version {installed} is outside engrava-mcp's "
            f"tested range ({ENGRAVA_SUPPORTED_RANGE}); behaviour is unverified. "
            "Align your engrava version if you hit unexpected results.",
            EngravaVersionWarning,
            stacklevel=2,
        )
