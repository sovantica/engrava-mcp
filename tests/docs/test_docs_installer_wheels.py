"""The staged builds are the real package under another version, and nothing else changed.

A sequence installs ``engrava`` at four versions and the server at two, all made by rewriting a
built wheel. These cases check the rewrite on a small wheel: the version, the ``.dist-info`` name,
the filename and ``RECORD`` change, every other member keeps its bytes, and the regenerated
``RECORD`` is true. They also check how the requirements of an extra are read.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import zipfile
from pathlib import Path

import pytest

from tests.docs.install_support import check_provenance
from tests.docs.installer_run import EnvReport
from tests.docs.installer_wheels import (
    active_requirements,
    fixture_wheel,
    record_row,
    rewrite_wheel,
    unmet_requirements,
    wheel_version,
)

METADATA = (
    "Metadata-Version: 2.4\nName: demo-pkg\nVersion: 1.2.3\nRequires-Dist: other>=1\n"
    "Requires-Dist: local-dep>=3.0; extra == 'local'\n"
    "Requires-Dist: gpu-dep; extra == 'local' and python_version < '3.0'\n"
    "Requires-Dist: hf-dep>=1; extra == 'hf'\n"
    "Provides-Extra: local\nProvides-Extra: hf\n\nVersion: 1.2.3 appears in the description\n"
)


def _toy_wheel(directory: Path) -> Path:
    """A wheel of a package ``demo_pkg`` at 1.2.3 with a module, data and a console script."""
    info = "demo_pkg-1.2.3.dist-info"
    files = {
        "demo_pkg/__init__.py": b"VALUE = 'demo_pkg 1.2.3'\n",
        "demo_pkg/data.txt": b"1.2.3\n",
        f"{info}/METADATA": METADATA.encode(),
        f"{info}/WHEEL": b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        f"{info}/entry_points.txt": b"[console_scripts]\ndemo = demo_pkg:main\n",
    }
    rows = [record_row(name, content) for name, content in files.items()]
    rows.append([f"{info}/RECORD", "", ""])
    record = "".join(f"{','.join(row)}\n" for row in rows)
    path = directory / "demo_pkg-1.2.3-py3-none-any.whl"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as written:
        for name, content in files.items():
            written.writestr(name, content)
        written.writestr(f"{info}/RECORD", record)
    return path


def _members(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def test_a_rewritten_wheel_changes_the_version_the_dist_info_the_filename_and_the_record_only(
    tmp_path: Path,
) -> None:
    """Every other member keeps its bytes; only the ``Version`` header of ``METADATA`` changes."""
    source = _toy_wheel(tmp_path)
    rewritten = rewrite_wheel(source, "9.8.7", tmp_path / "out")
    assert rewritten.name == "demo_pkg-9.8.7-py3-none-any.whl"
    assert wheel_version(rewritten) == "9.8.7"
    before, after = _members(source), _members(rewritten)
    assert [name.replace("1.2.3", "9.8.7") for name in before if "dist-info" in name] == [
        name for name in after if "dist-info" in name
    ]
    for name in ("demo_pkg/__init__.py", "demo_pkg/data.txt"):
        assert after[name] == before[name], name
    for name in ("WHEEL", "entry_points.txt"):
        assert (
            after[f"demo_pkg-9.8.7.dist-info/{name}"] == before[f"demo_pkg-1.2.3.dist-info/{name}"]
        )
    assert after["demo_pkg-9.8.7.dist-info/METADATA"].decode() == METADATA.replace(
        "\nVersion: 1.2.3\n", "\nVersion: 9.8.7\n", 1
    ), "the header is rewritten, the description's text is not"


def test_the_regenerated_record_lists_every_member_with_its_true_hash_and_size(
    tmp_path: Path,
) -> None:
    """``RECORD`` names every member but itself with the hash and size of its bytes."""
    rewritten = rewrite_wheel(_toy_wheel(tmp_path), "9.8.7", tmp_path / "out")
    members = _members(rewritten)
    rows = list(csv.reader(members["demo_pkg-9.8.7.dist-info/RECORD"].decode().splitlines()))
    listed = {row[0]: row for row in rows}
    assert set(listed) == set(members)
    assert listed["demo_pkg-9.8.7.dist-info/RECORD"] == ["demo_pkg-9.8.7.dist-info/RECORD", "", ""]
    for name, content in members.items():
        if name.endswith("/RECORD"):
            continue
        digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=").decode()
        assert listed[name] == [name, f"sha256={digest}", str(len(content))], name


def test_a_wheel_whose_metadata_has_no_matching_version_header_is_refused(tmp_path: Path) -> None:
    """The version being replaced must be the one the header carries; nothing is guessed."""
    source = _toy_wheel(tmp_path)
    with zipfile.ZipFile(source) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    members["demo_pkg-1.2.3.dist-info/METADATA"] = b"Metadata-Version: 2.4\nName: demo-pkg\n"
    broken = tmp_path / "broken"
    broken.mkdir()
    target = broken / source.name
    with zipfile.ZipFile(target, "w") as written:
        for name, content in members.items():
            written.writestr(name, content)
    with pytest.raises(AssertionError, match=r"no 'Version: 1\.2\.3' header"):
        rewrite_wheel(target, "9.8.7", tmp_path / "out")


def test_the_fixture_wheel_has_metadata_and_no_files(tmp_path: Path) -> None:
    """A candidate a resolver can see and an installer would install as an empty distribution."""
    path = fixture_wheel("torch", "99.0", tmp_path)
    assert path.name == "torch-99.0-py3-none-any.whl"
    members = _members(path)
    assert sorted(members) == [
        "torch-99.0.dist-info/METADATA",
        "torch-99.0.dist-info/RECORD",
        "torch-99.0.dist-info/WHEEL",
    ]
    assert b"Name: torch\nVersion: 99.0\n" in members["torch-99.0.dist-info/METADATA"]


def _names(wheel: Path, extra: str) -> list[str]:
    return [
        f"{requirement.name}{requirement.specifier}"
        for requirement in active_requirements(wheel, extra)
    ]


def test_the_requirements_with_an_extra_are_every_requirement_whose_marker_holds(
    tmp_path: Path,
) -> None:
    """Unconditional requirements count with the extra's own; a marker that fails excludes one."""
    wheel = _toy_wheel(tmp_path)
    assert _names(wheel, "local") == ["other>=1", "local-dep>=3.0"]
    assert _names(wheel, "hf") == ["other>=1", "hf-dep>=1"]
    assert _names(wheel, "absent") == ["other>=1"]


def test_an_environment_meets_a_requirement_only_with_an_installed_version_it_allows(
    tmp_path: Path,
) -> None:
    """An absent distribution and one below the floor are unmet; a version at the floor is met."""
    requirements = active_requirements(_toy_wheel(tmp_path), "local")

    def report(distributions: dict[str, str]) -> EnvReport:
        return EnvReport("/p", Path("/p/lib"), Path("/p/bin"), {}, {}, distributions)

    assert unmet_requirements(report({"Local_Dep": "3.0", "other": "1"}), requirements) == []
    assert unmet_requirements(report({"local-dep": "2.9", "other": "1"}), requirements) == [
        "local-dep 2.9 does not satisfy local-dep>=3.0"
    ]
    assert unmet_requirements(report({"other": "1"}), requirements) == [
        "local-dep>=3.0 is not installed"
    ]
    assert unmet_requirements(report({"local-dep": "3.0"}), requirements) == [
        "other>=1 is not installed"
    ], "an environment with only the extra's own distribution does not meet the extra"


def _install(wheel: Path, root: Path, extra_script: str) -> tuple[Path, Path]:
    """Lay a wheel out as an installer does, with one more script than its entry points name."""
    site, scripts = root / "lib" / "python3.12" / "site-packages", root / "bin"
    scripts.mkdir(parents=True)
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(site)
        names = [name for name in archive.namelist() if not name.endswith("/RECORD")]
    info = "demo_pkg-1.2.3.dist-info"
    (scripts / "demo").write_text("#!python\n", encoding="utf-8")
    (scripts / extra_script).write_text("#!python\n", encoding="utf-8")
    rows = [record_row(name, (site / name).read_bytes()) for name in names]
    rows += [["../../../bin/demo", "", ""], [f"../../../bin/{extra_script}", "", ""]]
    rows.append([f"{info}/RECORD", "", ""])
    (site / info / "RECORD").write_text(
        "".join(f"{','.join(row)}\n" for row in rows), encoding="utf-8"
    )
    return site, scripts


def test_a_script_an_installer_writes_beyond_the_entry_points_is_allowed_only_when_named(
    tmp_path: Path, case_tree: Path
) -> None:
    """``pip3.12`` beside ``pip`` is the installer's own; any other extra script still fails."""
    wheel = _toy_wheel(tmp_path)
    site, scripts = _install(wheel, case_tree / "env", "demo3.12")
    with pytest.raises(AssertionError, match="lists files the staged wheel does not"):
        check_provenance(wheel, site, scripts)
    check_provenance(wheel, site, scripts, installer_scripts=["demo3.12"])
    with pytest.raises(AssertionError, match="lists files the staged wheel does not"):
        check_provenance(wheel, site, scripts, installer_scripts=["other3.12"])
