"""Find pixi and explain what a missing packed-env archive needs.

The ``packed-env`` ``self-extracting`` mode transfers an archive built with
``pixi pack``. Nothing in a run builds it, so a run without the archive fails
up front with the command to build it, and with the way to get pixi when it is
not installed.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from fasthep_toolbench.availability import tool_availability
from fasthep_toolbench.loader import load_tool_binding

PIXI_INSTALL_COMMAND = "fasthep tools install pixi"


def find_pixi(
    *,
    project_dir: Path | None = None,
    global_bin_dir: Path | None = None,
) -> str | None:
    """Return the pixi executable: PATH first, then toolbench's install dirs."""
    on_path = shutil.which("pixi")
    if on_path is not None:
        return on_path
    spec = load_tool_binding("pixi", include_entry_points=False).spec
    availability = tool_availability(
        spec, project_dir=project_dir, global_bin_dir=global_bin_dir
    )
    return availability.path if availability.available else None


def pixi_missing_message() -> str:
    return (
        "pixi was not found on PATH or in the toolbench install dirs; "
        f"install it with `{PIXI_INSTALL_COMMAND}`"
    )


def pack_command(environment: str, archive_path: Path) -> str:
    return (
        f"pixi pack --environment {environment} --ignore-pypi-non-wheel "
        f"--create-executable --output-file {archive_path}"
    )


def missing_archive_message(
    archive_path: Path, environment: str, *, pixi: str | None
) -> str:
    lines = [
        (
            "execution.environment (packed-env, self-extracting): the archive "
            f"{archive_path} does not exist."
        ),
        f"Build it with: {pack_command(environment, archive_path)}",
    ]
    if pixi is None:
        lines.append(pixi_missing_message() + ".")
    lines.append(
        "Without pixi, use execution.environment.type: shared-prefix (a prefix on "
        "a shared filesystem, no archive)."
    )
    return "\n".join(lines)


def require_packed_archive(archive_path: Path, environment: str) -> Path:
    """Return the archive, or raise ``FileNotFoundError`` saying how to get one."""
    if archive_path.is_file():
        return archive_path
    raise FileNotFoundError(
        missing_archive_message(archive_path, environment, pixi=find_pixi())
    )
