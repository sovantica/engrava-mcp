"""The PowerShell activation line of the contributor setup, run in ``pwsh`` on Windows.

The line is run exactly as the document writes it (raw text, not split into words, which would
drop its backslashes) in a session whose working directory holds a ``.venv`` made with
``python -m venv .venv``. Afterwards the session's ``VIRTUAL_ENV`` must be that ``.venv`` and the
``python`` it finds must lie in ``.venv\\Scripts``. The PowerShell is the executable
``ENGRAVA_DOCS_POWERSHELL`` names, not whatever ``PATH`` finds first. The module is collected only
on Windows (see ``conftest.py``).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.docs.registry import example

pytestmark = pytest.mark.external

#: The variable that names the PowerShell executable the job provisions; ``PATH`` is not searched.
POWERSHELL_VARIABLE = "ENGRAVA_DOCS_POWERSHELL"


def _windows_environment(home: Path, powershell: str) -> dict[str, str]:
    """Build the environment of the case from an allowlist."""
    system_root = os.environ["SYSTEMROOT"]
    interpreter = Path(sys.executable).parent
    temp = home / "temp"
    temp.mkdir(parents=True, exist_ok=True)
    return {
        "SystemRoot": system_root,
        "SystemDrive": os.environ.get("SYSTEMDRIVE", "C:"),
        "COMSPEC": os.environ.get("COMSPEC", str(Path(system_root) / "System32" / "cmd.exe")),
        "PATHEXT": ".COM;.EXE;.BAT;.CMD",
        "PATH": os.pathsep.join(
            [
                str(interpreter),
                str(interpreter / "Scripts"),
                str(Path(powershell).parent),
                str(Path(system_root) / "System32"),
                system_root,
            ]
        ),
        "USERPROFILE": str(home),
        "HOME": str(home),
        "TEMP": str(temp),
        "TMP": str(temp),
    }


def test_the_powershell_activation_line_activates_the_virtual_environment(case_tree: Path) -> None:
    """The documented ``Activate.ps1`` line makes ``.venv`` the session's environment."""
    line = example("C1.ps1")
    assert line.item.command is not None
    assert line.item.command.is_powershell
    raw = line.raw
    assert raw == line.entry.approved["raw"]
    assert line.annotation == line.entry.approved["annotation"] == "Windows"
    assert example("C1.venv").argv == ["python", "-m", "venv", ".venv"]

    powershell = os.environ.get(POWERSHELL_VARIABLE, "")
    assert powershell, f"{POWERSHELL_VARIABLE} is unset: the job names the PowerShell it provisions"
    assert Path(powershell).is_file(), f"{POWERSHELL_VARIABLE} names {powershell}, which is no file"
    env = _windows_environment(case_tree / "home", powershell)
    work = case_tree / "work"
    work.mkdir()
    created = subprocess.run(
        [sys.executable, "-m", "venv", ".venv"],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert created.returncode == 0, created.stderr

    script = (
        f"$ErrorActionPreference = 'Stop'\n{raw}\n"
        "Write-Output $env:VIRTUAL_ENV\nWrite-Output (Get-Command python).Source"
    )
    ran = subprocess.run(  # noqa: S603
        [powershell, "-NoProfile", "-NonInteractive", "-Command", script],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ran.returncode == 0, f"{raw}\n{ran.stdout}\n{ran.stderr}"
    virtual_env, python = ran.stdout.strip().splitlines()[-2:]
    venv = work / ".venv"
    # The temporary directory can be spelled with an 8.3 short name on one side and the long name
    # on the other, so the directory is compared, not its spelling.
    assert Path(virtual_env).samefile(venv), virtual_env
    assert Path(python).parent.samefile(venv / "Scripts"), python
