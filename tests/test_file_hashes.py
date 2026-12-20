"""The packed-environment and probe hashes are toolbench's file_sha256."""

from __future__ import annotations

import hashlib
from pathlib import Path

from fasthep_toolbench.misc import file_sha256

from fasthep_distributed._dask._worker_env import _file_record
from fasthep_distributed.probe._config import ProbeConfig
from fasthep_distributed.probe._submit import submit_context


def test_packed_environment_and_probe_hashes_equal_file_sha256(tmp_path: Path) -> None:
    lockfile = tmp_path / "pixi.lock"
    lockfile.write_bytes(b"locked\n" * 5000)
    expected = hashlib.sha256(lockfile.read_bytes()).hexdigest()

    assert file_sha256(lockfile) == expected
    assert _file_record(lockfile)["sha256"] == expected
    context = submit_context(
        ProbeConfig(prefix=tmp_path, probe_root=tmp_path, lockfile=lockfile)
    )
    assert context["lockfile"]["sha256"] == expected
