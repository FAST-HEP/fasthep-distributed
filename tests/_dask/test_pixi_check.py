from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from hepflow.build_layout import BuildPaths

from fasthep_distributed._dask import _pixi
from fasthep_distributed._dask._worker_env import (
    pack_pixi_environment,
    prepare_worker_environment,
)

ARCHIVE = "execution/worker-environments/env.sh"


def _execution(**environment: Any) -> dict[str, Any]:
    return {"environment": {"type": "packed-env", **environment}}


def _paths(tmp_path: Path) -> BuildPaths:
    return BuildPaths(root=tmp_path / "build")


def test_missing_archive_without_pixi_names_the_install_and_shared_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_pixi, "find_pixi", lambda **kwargs: None)

    with pytest.raises(FileNotFoundError) as excinfo:
        prepare_worker_environment(_execution(), build_paths=_paths(tmp_path))

    message = str(excinfo.value)
    assert "fasthep tools install pixi" in message
    assert "shared-prefix" in message
    assert "pixi pack --environment default" in message


def test_missing_archive_with_pixi_gives_the_pack_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_pixi, "find_pixi", lambda **kwargs: "/x/pixi")

    with pytest.raises(FileNotFoundError) as excinfo:
        prepare_worker_environment(
            _execution(environment="prod"), build_paths=_paths(tmp_path)
        )

    message = str(excinfo.value)
    assert "pixi pack --environment prod" in message
    assert "--create-executable" in message
    assert str(tmp_path / "build" / ARCHIVE) in message
    assert "was not found" not in message


def test_existing_archive_does_not_need_pixi(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(**kwargs: Any) -> None:
        raise AssertionError("pixi must not be looked up when the archive exists")

    monkeypatch.setattr(_pixi, "find_pixi", fail)
    archive = tmp_path / "build" / ARCHIVE
    archive.parent.mkdir(parents=True)
    archive.write_text("#!/bin/sh\n", encoding="utf-8")

    prepared = prepare_worker_environment(_execution(), build_paths=_paths(tmp_path))

    assert prepared is not None
    assert prepared.transfer_files == [archive]


def test_relative_archive_path_resolves_against_the_build_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_pixi, "find_pixi", lambda **kwargs: None)
    archive = tmp_path / "build" / "mine" / "env.sh"
    archive.parent.mkdir(parents=True)
    archive.write_text("#!/bin/sh\n", encoding="utf-8")

    prepared = prepare_worker_environment(
        _execution(archive_path="mine/env.sh"), build_paths=_paths(tmp_path)
    )

    assert prepared is not None
    assert prepared.transfer_files == [archive]


def test_shared_prefix_never_runs_the_archive_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the archive check must not run")

    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.require_packed_archive", fail
    )
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.prepare_shared_prefix_environment",
        lambda *args, **kwargs: "shared",
    )

    prepared = prepare_worker_environment(
        {"environment": {"type": "shared-prefix", "prefix": str(tmp_path)}},
        build_paths=_paths(tmp_path),
    )

    assert prepared == "shared"


def test_find_pixi_falls_back_to_the_toolbench_install_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    pixi = bin_dir / "pixi"
    pixi.write_text("#!/bin/sh\n", encoding="utf-8")
    pixi.chmod(0o755)

    found = _pixi.find_pixi(project_dir=tmp_path / "proj", global_bin_dir=bin_dir)

    assert found == str(pixi)


def test_find_pixi_is_none_when_pixi_is_nowhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))

    assert (
        _pixi.find_pixi(
            project_dir=tmp_path / "proj", global_bin_dir=tmp_path / "nothing"
        )
        is None
    )


def test_pack_pixi_environment_without_pixi_says_how_to_install_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.find_pixi", lambda **kwargs: None
    )

    with pytest.raises(RuntimeError, match="fasthep tools install pixi"):
        pack_pixi_environment(tmp_path / "env.sh", environment="default")
