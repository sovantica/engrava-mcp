"""The oracles of the installer layer that read evidence and need no installer to be tested.

They take what a sequence recorded (the index's request records, pip's log, a lock file, an error
message) and decide whether it shows what the sequence claims. Each is exercised in the default
selection with evidence that is good and with evidence that is not, so a sequence does not pass
because its oracle could not fail.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlsplit

from packaging.tags import Tag, compatible_tags, cpython_tags
from packaging.utils import canonicalize_name, parse_wheel_filename

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping, Sequence

    from tests.docs.installer_index import LoggedRequest

#: The pages step 2 of the proxy sequence must have read through the proxy: they show it reached
#: PyPI, since pip would not ask the index for a ``torch`` it already has.
RELAYED_PAGES = ("sentence-transformers", "httpx")

_ATTEMPT = re.compile(r"Getting page (?P<url>\S+)")
_FETCHED = re.compile(r"Fetched page (?P<url>\S+) as ")
_SKIPPED = re.compile(r"Skipping page (?P<url>\S+) because (?P<why>.*)")
_FAILED = re.compile(r"Could not fetch URL (?P<url>\S+?): (?P<why>.*) - skipping")


def _page_attempts(pip_log: str) -> tuple[list[tuple[str, str]], list[str]]:
    """Every page pip attempted with the result of each attempt, and the attempts with none.

    A line ``Getting page URL`` opens an attempt. The next ``Fetched page``, ``Skipping page`` or
    ``Could not fetch URL`` line for that URL closes it; a second attempt before the first was
    closed, or an attempt still open at the end, has no result.
    """
    results: list[tuple[str, str]] = []
    open_urls: list[str] = []
    unresolved: list[str] = []
    for line in pip_log.splitlines():
        attempt = _ATTEMPT.search(line)
        fetched = _FETCHED.search(line)
        skipped = _SKIPPED.search(line)
        failed = _FAILED.search(line)
        if attempt:
            if attempt["url"] in open_urls:
                unresolved.append(attempt["url"])
            else:
                open_urls.append(attempt["url"])
        elif fetched or skipped or failed:
            found = fetched or skipped or failed
            assert found is not None
            url = found["url"]
            if url in open_urls:
                open_urls.remove(url)
            if fetched:
                results.append((url, "ok"))
            elif skipped:
                results.append((url, f"skipped: {skipped['why']}"))
            else:
                results.append((url, f"failed: {failed['why'] if failed else ''}"))
    return results, [*unresolved, *open_urls]


def _relayed_in_full(request: LoggedRequest, path: str, answer: int) -> bool:
    """Whether a record is a complete GET relay of exactly this path with this upstream answer.

    A HEAD, a record of another path, a send that was cut short and, for a page, a response with
    no bytes are not a relay of the page that pip read.
    """
    return (
        request.method == "GET"
        and request.path == path
        and request.complete
        and request.status == answer
        and request.upstream == str(answer)
        and (answer != 200 or request.sent > 0)
    )


def check_relays(
    requests: Sequence[LoggedRequest],
    pip_log: str,
    *,
    base_url: str,
    manifest: Collection[str],
) -> None:
    """Compare what pip read in a step with what the proxy relayed during it.

    The check starts from each page pip attempted outside the manifest, and matches the exact
    request path of that URL. A page pip fetched needs a complete GET relay of that path with a
    200 from the proxy and from upstream, and a 404 pip reported needs a complete GET relay of that
    path with a 404 from the proxy and from upstream. A HEAD, a record of another path, a cut send
    and a response with no bytes are no evidence. A skip, a failed fetch of another kind and an
    attempt with no result all fail, whatever came later. Every proxy record is checked, not the
    last of each project: any 502 fails. An incomplete send does not fail by itself: a client that
    gave up on a slow answer and asked again leaves a cut record beside the complete one pip read.
    A cut send is excused only by a complete relay of the same path that pip's log also shows as
    read. ``sentence-transformers`` and ``httpx`` were relayed with an upstream 200 and read by pip,
    which shows the step reached PyPI; ``torch`` is held to the same standard whenever the proxy saw
    a request for it.

    Raises:
        AssertionError: When the evidence does not show that.

    """
    skip = {str(canonicalize_name(name)) for name in manifest}
    relays = [r for r in requests if r.kind == "page" and r.project not in skip]
    refused = [r for r in relays if r.status == 502]
    assert not refused, f"relays that failed: {refused}"
    results, unresolved = _page_attempts(pip_log)

    def outside(url: str) -> bool:
        return url.startswith(base_url) and url.rstrip("/").rsplit("/", 1)[-1] not in skip

    assert not [url for url in unresolved if outside(url)], (
        f"pip attempted pages that have no result: {[u for u in unresolved if outside(u)]}"
    )
    wanted = [*RELAYED_PAGES, *(["torch"] if any(r.project == "torch" for r in relays) else [])]
    for project in wanted:
        assert any(r.project == project for r in relays), (
            f"pip never asked for {project}: the step did not reach PyPI"
        )
    answered: set[str] = set()
    for url, result in results:
        if not outside(url):
            continue
        path = urlsplit(url).path
        ours = [r for r in relays if r.path == path]
        if result == "ok":
            assert any(_relayed_in_full(r, path, 200) for r in ours), (
                f"pip read {url} but the proxy has no complete relay of it (a GET answered 200 "
                f"from an upstream 200, with its bytes sent): {ours}"
            )
        else:
            assert result.startswith("failed: 404"), f"pip could not read {url}: {result}"
            assert any(_relayed_in_full(r, path, 404) for r in ours), (
                f"pip read a 404 for {url} that the proxy did not return in full from an upstream "
                f"404: {ours}"
            )
        answered.add(path)
    for cut in (r for r in relays if not r.complete):
        assert cut.path in answered, (
            f"{cut.path}: a send was cut short and there is no complete relay of the page that "
            f"pip's log shows it read: {[r for r in relays if r.path == cut.path]}"
        )
    for project in wanted:
        answers = [r for r in relays if r.project == project]
        assert all(r.upstream == "200" and r.status in {200, 304} for r in answers), (
            f"{project} was not relayed from an upstream 200: {answers}"
        )
        mine = [(u, r) for u, r in results if u == f"{base_url}{project}/"]
        assert mine, f"pip has no result for the {project} page"
        assert all(result == "ok" for _url, result in mine), (
            f"pip did not read the {project} page in full: {mine}"
        )


_NOT_FOUND = re.compile(
    r"(?:Could not find a version that satisfies the requirement"
    r"|No matching distribution found for)"
    r"\s+(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)"
)


def missing_requirements(output: str) -> set[str]:
    """The canonical names of the requirements pip says it cannot find, from its output.

    The name is the identifier that opens the requirement pip prints (a specifier, an extra or a
    marker after it is dropped, and so is its trailing punctuation), so ``torchvision`` is not
    ``torch`` and ``torch>=1.11; python_version >= "3"`` is.
    """
    return {str(canonicalize_name(found["name"])) for found in _NOT_FOUND.finditer(output)}


def nvidia_distributions(names: Iterable[str]) -> list[str]:
    """The distributions that are NVIDIA's, whichever way their names are written.

    ``nvidia_cublas_cu12`` and ``nvidia-cublas-cu12`` are one distribution, so the prefix is tested
    on the canonical name.
    """
    return sorted(name for name in names if str(canonicalize_name(name)).startswith("nvidia-"))


def manylinux_x86_64_platforms(newest_glibc_minor: int = 28) -> list[str]:
    """The Linux x86-64 platform tags an installer tries, best first, in packaging's order.

    Each ``manylinux_2_<minor>`` comes from the newest glibc down to 2.5, and the legacy names sit
    where their glibc version does: ``manylinux2014`` right after ``manylinux_2_17``,
    ``manylinux2010`` after ``manylinux_2_12`` and ``manylinux1`` after ``manylinux_2_5``.
    """
    legacy = {17: "manylinux2014", 12: "manylinux2010", 5: "manylinux1"}
    platforms = []
    for minor in range(newest_glibc_minor, 4, -1):
        platforms.append(f"manylinux_2_{minor}_x86_64")
        if minor in legacy:
            platforms.append(f"{legacy[minor]}_x86_64")
    return [*platforms, "linux_x86_64"]


def target_tags() -> list[Tag]:
    """The tags of CPython 3.12 on Linux x86-64 (``manylinux_2_28``), best match first."""
    platforms = manylinux_x86_64_platforms()
    return [
        *cpython_tags((3, 12), platforms=platforms),
        *compatible_tags((3, 12), interpreter="cp312", platforms=platforms),
    ]


def locked_wheel(package: Mapping[str, Any], tags: Sequence[Tag]) -> Mapping[str, Any]:
    """The wheel of a locked package that an installer would take for the target.

    Wheels are ranked by the best tag of each in the target's own order, and between wheels of the
    same rank the higher build tag wins; the filename and the lock's order do not decide.

    Raises:
        AssertionError: When no wheel of the package fits the target (a source build would follow).

    """
    ranked = []
    for wheel in package.get("wheels", []):
        filename = unquote(wheel["url"].rsplit("/", 1)[-1])
        _name, _version, build, wheel_tags = parse_wheel_filename(filename)
        ranks = [tags.index(tag) for tag in wheel_tags if tag in tags]
        if ranks:
            ranked.append((min(ranks), -(build[0] if build else 0), wheel))
    assert ranked, f"{package['name']} has no wheel for the target: install would build a source"
    return min(ranked, key=lambda item: (item[0], item[1]))[2]
