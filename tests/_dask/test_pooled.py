from __future__ import annotations

import io
import json
import subprocess
import sys
import tarfile
import types
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pytest
from hepflow.build_layout import BuildPaths

from fasthep_distributed._dask._pooled import (
    DaskPooledCluster,
    DaskPooledHTCondorCluster,
    normalize_pooled_worker_pools,
)
from fasthep_distributed._dask._worker_env import (
    EditableDistribution,
    EditableSnapshot,
    PackedPixiEnvironmentSpec,
    PreparedWorkerEnvironment,
    WorkerCredential,
    build_editable_snapshot,
    build_htcondor_worker_environment_job_kwargs,
    build_packed_pixi_worker_environment,
    discover_editable_distributions,
    installed_package_records,
    pack_relocatable_prefix,
    prepare_shared_prefix_environment,
    prepare_staged_execution_files,
    prepare_worker_environment,
    resolve_pixi_prefix,
    validate_packed_prefix_archive,
    verify_source_prefix_imports,
    verify_transfer_files,
    x509_proxy_from_environment,
)


class FakeJob:
    pass


class FakePooledCluster(DaskPooledCluster):
    job_cls = FakeJob


def test_pooled_cluster_creates_scheduler_spec() -> None:
    cluster = FakePooledCluster(
        pools=_pool_config(),
        scheduler_options={"dashboard_address": ":0"},
        start=False,
    )

    assert cluster.scheduler_spec["options"] == {"dashboard_address": ":0"}


def test_pooled_cluster_creates_initial_worker_specs() -> None:
    cluster = FakePooledCluster(pools=_pool_config(), start=False)

    assert sorted(cluster.worker_spec) == [
        "default-0",
        "default-1",
        "high_memory-0",
    ]
    assert cluster.worker_spec["default-0"]["cls"] is FakeJob
    assert "pool" not in cluster.worker_spec["default-0"]["options"]
    assert "pool" not in cluster.worker_spec["high_memory-0"]["options"]
    assert cluster._worker_pool == {
        "default-0": "default",
        "default-1": "default",
        "high_memory-0": "high_memory",
    }


def test_pooled_cluster_worker_specs_keep_distinct_job_kwargs() -> None:
    cluster = FakePooledCluster(pools=_pool_config(), start=False)

    assert cluster.worker_spec["default-0"]["options"]["memory"] == "4GB"
    assert cluster.worker_spec["high_memory-0"]["options"]["memory"] == "32GB"
    assert cluster.worker_spec["default-0"]["options"]["worker_extra_args"] == [
        "--resources",
        "resource.default=1",
    ]
    assert cluster.worker_spec["high_memory-0"]["options"]["worker_extra_args"] == [
        "--resources",
        "resource.high_memory=1",
    ]


def test_pooled_cluster_common_job_kwargs_merge_with_pool_overrides() -> None:
    cluster = FakePooledCluster(
        pools={
            "default": {
                "workers": 1,
                "job_kwargs": {
                    "memory": "4GB",
                    "resources": {"resource.default": 1},
                },
            },
            "high_memory": {
                "workers": 1,
                "job_kwargs": {
                    "memory": "32GB",
                    "job_extra_directives": {"RequestMemory": "32768"},
                    "job_script_prologue": ["echo pool"],
                    "resources": {"resource.high_memory": 1},
                },
            },
        },
        job_kwargs={
            "cores": 1,
            "memory": "2GB",
            "python": "./env/bin/python",
            "job_extra_directives": {"should_transfer_files": "YES"},
            "job_script_prologue": ["echo common"],
        },
        start=False,
    )

    assert cluster.worker_spec["default-0"]["options"]["memory"] == "4GB"
    assert cluster.worker_spec["default-0"]["options"]["python"] == "./env/bin/python"
    assert cluster.worker_spec["high_memory-0"]["options"]["memory"] == "32GB"
    assert cluster.worker_spec["high_memory-0"]["options"]["job_extra_directives"] == {
        "should_transfer_files": "YES",
        "RequestMemory": "32768",
    }
    assert cluster.worker_spec["high_memory-0"]["options"]["job_script_prologue"] == [
        "echo common",
        "echo pool",
    ]


def test_pooled_cluster_scale_mapping_replaces_worker_targets() -> None:
    cluster = FakePooledCluster(pools=_pool_config(), start=False)

    cluster.scale({"default": 1, "high_memory": 2})

    assert sorted(cluster.worker_spec) == [
        "default-0",
        "high_memory-0",
        "high_memory-1",
    ]
    assert cluster._worker_pool == {
        "default-0": "default",
        "high_memory-0": "high_memory",
        "high_memory-1": "high_memory",
    }


def test_pooled_cluster_integer_scale_zero_clears_multiple_pools() -> None:
    cluster = FakePooledCluster(pools=_pool_config(), start=False)

    cluster.scale(0)

    assert cluster.worker_spec == {}
    assert cluster._worker_pool == {}


def test_pooled_cluster_normalize_scale_zero_targets_all_pools() -> None:
    cluster = FakePooledCluster(pools=_pool_config(), start=False)

    assert cluster._normalize_scale(0) == {"default": 0, "high_memory": 0}


def test_pooled_cluster_integer_scale_supports_single_default_pool() -> None:
    cluster = FakePooledCluster(
        pools={
            "default": {
                "workers": 1,
                "job_kwargs": {
                    "cores": 1,
                    "memory": "4GB",
                    "resources": {"resource.default": 1},
                },
            }
        },
        start=False,
    )

    cluster.scale(3)

    assert sorted(cluster.worker_spec) == ["default-0", "default-1", "default-2"]


def test_pooled_cluster_integer_scale_errors_for_multiple_pools() -> None:
    cluster = FakePooledCluster(pools=_pool_config(), start=False)

    with pytest.raises(
        ValueError,
        match="Integer scale is only supported for a single default pool",
    ):
        cluster.scale(3)


def test_pooled_cluster_unknown_pool_errors_clearly() -> None:
    cluster = FakePooledCluster(pools=_pool_config(), start=False)

    with pytest.raises(ValueError, match="Unknown Dask worker pool 'missing'"):
        cluster.scale({"missing": 1})


@pytest.mark.parametrize("workers", [-1, "two"])
def test_pooled_cluster_invalid_worker_counts_error(workers: Any) -> None:
    with pytest.raises(ValueError, match=r"pools\['default'\]\.workers must be"):
        normalize_pooled_worker_pools(
            {"default": {"workers": workers, "job_kwargs": {}}}
        )


def test_pooled_cluster_invalid_scale_count_errors() -> None:
    cluster = FakePooledCluster(pools=_pool_config(), start=False)

    with pytest.raises(ValueError, match=r"scale\['default'\] must be"):
        cluster.scale({"default": -1})


def test_packed_pixi_environment_spec_serializes() -> None:
    spec = PackedPixiEnvironmentSpec(
        environment="default",
        archive_path="debug/distributed/htcondor/env.sh",
        worker_env_dir="worker-env",
    )

    assert spec.to_dict() == {
        "type": "packed-pixi",
        "environment": "default",
        "archive_path": "debug/distributed/htcondor/env.sh",
        "worker_env_dir": "worker-env",
    }


def test_packed_pixi_worker_environment_describes_unpack() -> None:
    env = build_packed_pixi_worker_environment(
        PackedPixiEnvironmentSpec(
            environment="default",
            archive_path="debug/distributed/htcondor/env.sh",
            worker_env_dir="worker-env",
        )
    )

    assert env.python == "./worker-env/bin/python"
    assert env.transfer_files == [Path("debug/distributed/htcondor/env.sh")]
    assert any(
        "./env.sh --output-directory . --env-name worker-env" in item
        for item in env.prologue
    )
    assert any("./worker-env/bin/python --version" in item for item in env.prologue)


def test_htcondor_worker_environment_job_kwargs_include_transfer_directives(
    tmp_path: Path,
) -> None:
    paths = {
        "logs": tmp_path / "logs",
        "out": tmp_path / "out",
        "err": tmp_path / "err",
    }
    env = build_packed_pixi_worker_environment(
        PackedPixiEnvironmentSpec(
            environment="default",
            archive_path=str(tmp_path / "env.sh"),
            worker_env_dir="worker-env",
        )
    )
    kwargs = build_htcondor_worker_environment_job_kwargs(env, log_paths=paths)

    directives = cast("Mapping[str, str]", kwargs["job_extra_directives"])
    assert directives["should_transfer_files"] == "YES"
    assert directives["when_to_transfer_output"] == "ON_EXIT"
    assert directives["transfer_executable"] == "False"
    assert directives["transfer_output_files"] == '""'
    assert directives["transfer_input_files"].endswith("/env.sh")
    assert "out/worker-$(ClusterId).$(ProcId).out" in directives["Output"]
    assert "err/worker-$(ClusterId).$(ProcId).err" in directives["Error"]
    assert kwargs["python"] == "./worker-env/bin/python"
    assert not Path(str(kwargs["python"])).is_absolute()
    prologue = cast("list[str]", kwargs["job_script_prologue"])
    assert any(
        "./env.sh --output-directory . --env-name worker-env" in item
        for item in prologue
    )


def test_x509_proxy_from_environment_returns_none_when_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("X509_USER_PROXY", raising=False)

    assert x509_proxy_from_environment() is None


def test_x509_proxy_from_environment_can_require_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("X509_USER_PROXY", raising=False)

    with pytest.raises(ValueError, match="X509_USER_PROXY is not set"):
        x509_proxy_from_environment(required=True)


def test_x509_proxy_from_environment_resolves_existing_proxy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proxy = tmp_path / "x509up_u12345"
    proxy.write_text("secret proxy bytes", encoding="utf-8")
    monkeypatch.setenv("X509_USER_PROXY", str(proxy))

    credential = x509_proxy_from_environment()

    assert credential == WorkerCredential(
        type="x509_proxy",
        source_path=proxy.resolve(),
        target_name="x509_proxy",
        env_var="X509_USER_PROXY",
    )


def test_x509_proxy_from_environment_errors_for_missing_proxy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proxy = tmp_path / "missing-proxy"
    monkeypatch.setenv("X509_USER_PROXY", str(proxy))

    with pytest.raises(FileNotFoundError, match="missing X509 proxy file"):
        x509_proxy_from_environment()


def test_htcondor_worker_environment_job_kwargs_include_x509_credential(
    tmp_path: Path,
) -> None:
    paths = {
        "logs": tmp_path / "logs",
        "out": tmp_path / "out",
        "err": tmp_path / "err",
    }
    env_archive = tmp_path / "env.sh"
    proxy = tmp_path / "x509up_u12345"
    env_archive.write_text("env", encoding="utf-8")
    proxy.write_text("secret proxy bytes", encoding="utf-8")
    env = build_packed_pixi_worker_environment(
        PackedPixiEnvironmentSpec(
            environment="default",
            archive_path=str(env_archive),
            worker_env_dir="worker-env",
        ),
        credentials=[
            WorkerCredential(
                type="x509_proxy",
                source_path=proxy,
                target_name="x509_proxy",
                env_var="X509_USER_PROXY",
            )
        ],
    )

    kwargs = build_htcondor_worker_environment_job_kwargs(env, log_paths=paths)

    directives = cast("Mapping[str, str]", kwargs["job_extra_directives"])
    transfer_files = directives["transfer_input_files"]
    assert str(env_archive.resolve()) in transfer_files
    assert str(proxy.resolve()) in transfer_files
    prologue = cast("list[str]", kwargs["job_script_prologue"])
    assert any("configuring x509_proxy credential" in item for item in prologue)
    assert 'export X509_USER_PROXY="$X509_USER_PROXY_TARGET"' in prologue
    assert 'chmod 600 "$X509_USER_PROXY"' in prologue
    assert not any("secret proxy bytes" in item for item in prologue)
    assert any(
        "./env.sh --output-directory . --env-name worker-env" in item
        for item in prologue
    )


def test_htcondor_worker_environment_transfer_basenames_must_be_unique(
    tmp_path: Path,
) -> None:
    paths = {
        "logs": tmp_path / "logs",
        "out": tmp_path / "out",
        "err": tmp_path / "err",
    }
    first = tmp_path / "a" / "x509_proxy"
    second = tmp_path / "b" / "x509_proxy"
    env = build_packed_pixi_worker_environment(
        PackedPixiEnvironmentSpec(
            environment="default",
            archive_path=str(first),
            worker_env_dir="worker-env",
        ),
        credentials=[
            WorkerCredential(
                type="x509_proxy",
                source_path=second,
                target_name="x509_proxy",
                env_var="X509_USER_PROXY",
            )
        ],
    )

    with pytest.raises(ValueError, match="unique basenames"):
        build_htcondor_worker_environment_job_kwargs(env, log_paths=paths)


def test_resolve_pixi_prefix_uses_current_python_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prefix = tmp_path / "prefix"
    (prefix / "bin").mkdir(parents=True)
    (prefix / "bin" / "python").write_text("", encoding="utf-8")
    monkeypatch.setattr("fasthep_distributed._dask._worker_env.sys.prefix", str(prefix))

    assert resolve_pixi_prefix() == prefix.resolve()


def test_resolve_pixi_prefix_rejects_named_sources(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="source='current'"):
        resolve_pixi_prefix("analysis")


def test_resolve_pixi_prefix_errors_for_missing_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.sys.prefix",
        str(tmp_path / "missing"),
    )

    with pytest.raises(FileNotFoundError, match="Current Python prefix does not exist"):
        resolve_pixi_prefix()


def test_pack_relocatable_prefix_uses_conda_pack(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_pack(**kwargs: Any) -> None:
        calls.append(kwargs)
        Path(str(kwargs["output"])).write_text("archive", encoding="utf-8")

    monkeypatch.setitem(
        sys.modules, "conda_pack", types.SimpleNamespace(pack=fake_pack)
    )
    archive = pack_relocatable_prefix(tmp_path / "prefix", tmp_path / "env.tar.gz")

    assert archive == tmp_path / "env.tar.gz"
    assert calls == [
        {
            "prefix": str(tmp_path / "prefix"),
            "output": str(tmp_path / "env.tar.gz"),
            "force": True,
            "ignore_editable_packages": True,
        }
    ]


def test_discover_editable_distributions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    site = tmp_path / "site-packages"
    dist_info = site / "fasthep_workshop-1.2.3.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "METADATA").write_text(
        "Name: fasthep-workshop\nVersion: 1.2.3\n",
        encoding="utf-8",
    )
    source = tmp_path / "src" / "workshop"
    source.mkdir(parents=True)
    (source / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    (dist_info / "direct_url.json").write_text(
        json.dumps({"url": f"file://{source}", "dir_info": {"editable": True}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.sysconfig.get_path",
        lambda *args, **kwargs: str(site),
    )

    assert discover_editable_distributions(tmp_path / "prefix") == [
        EditableDistribution(
            name="fasthep-workshop",
            version="1.2.3",
            source_path=source.resolve(),
        )
    ]


def test_installed_package_records_include_versions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    site = tmp_path / "site-packages"
    dist_info = site / "fasthep_flow-1.2.3.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "METADATA").write_text(
        "Name: fasthep-flow\nVersion: 1.2.3\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.sysconfig.get_path",
        lambda *args, **kwargs: str(site),
    )

    assert installed_package_records(tmp_path / "prefix") == [
        {"name": "fasthep-flow", "version": "1.2.3", "editable": False}
    ]


def test_build_editable_snapshot_installs_offline_and_records_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "src"
    source.mkdir()

    def fake_run(
        cmd: list[str],
        *,
        check: bool,
        capture_output: bool,
        text: bool,
    ) -> None:
        assert check is True
        assert "--no-index" in cmd
        assert "--no-deps" in cmd
        assert "--no-build-isolation" in cmd
        snapshot_dir = Path(cmd[cmd.index("--target") + 1])
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        (snapshot_dir / "hepflow").mkdir()
        (snapshot_dir / "hepflow" / "__init__.py").write_text(
            "__version__ = 'snapshot'\n",
            encoding="utf-8",
        )

    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.subprocess.run",
        fake_run,
    )
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.vcs_state", lambda path: None
    )
    snapshot = build_editable_snapshot(
        [
            EditableDistribution(
                name="fasthep-flow",
                version="1.0.0",
                source_path=source,
            )
        ],
        output_file=tmp_path / "env" / "editable-snapshot.tar.gz",
    )

    assert snapshot.archive == tmp_path / "env" / "editable-snapshot.tar.gz"
    assert snapshot.archive.exists()
    assert snapshot.manifest_entries[0]["name"] == "fasthep-flow"
    assert snapshot.manifest_entries[0]["snapshot"]["sha256"]


def test_prepare_prefix_environment_creates_archive_bootstrap_and_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prefix = tmp_path / "prefix"
    (prefix / "bin").mkdir(parents=True)
    (prefix / "bin" / "python").write_text("", encoding="utf-8")
    monkeypatch.setattr("fasthep_distributed._dask._worker_env.sys.prefix", str(prefix))
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.pack_relocatable_prefix",
        lambda prefix, output: output.write_text("archive", encoding="utf-8") or output,
    )
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.discover_editable_distributions",
        lambda prefix: [],
    )
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.required_fasthep_imports",
        lambda prefix, editables: ["distributed", "hepflow"],
    )
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.verify_source_prefix_imports",
        lambda prefix, *, required_imports: None,
    )
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.validate_packed_prefix_archive",
        lambda archive_path, **kwargs: None,
    )
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.installed_package_records",
        lambda prefix: [{"name": "fasthep-flow", "version": "1.0.0", "editable": True}],
    )

    prepared = prepare_worker_environment(
        {
            "environment": {
                "type": "packed-pixi",
                "mode": "prefix",
            }
        },
        build_paths=BuildPaths(root=tmp_path / "build"),
    )

    assert prepared is not None
    assert prepared.python == "./worker-env/bin/python"
    assert prepared.transfer_files == []
    assert prepared.environment_archive is not None
    assert prepared.bootstrap_script is not None
    bootstrap = prepared.bootstrap_script
    script = bootstrap.read_text(encoding="utf-8")
    assert "archive.extractall(destination, filter='data')" in script
    assert 'fasthep_extract_archive "$ENV_ARCHIVE" worker-env' in script
    assert "./worker-env/bin/conda-unpack" in script
    assert script.index("conda-unpack") < script.index("distributed.cli.dask_worker")
    manifest = json.loads(prepared.environment_manifest.read_text(encoding="utf-8"))
    assert manifest["source"] == "current"
    assert manifest["resolved_prefix"] == str(prefix.resolve())
    assert manifest["packages"][0]["name"] == "fasthep-flow"
    assert manifest["archive"]["sha256"]
    assert manifest["editable_snapshot"] is None
    environment_archive = prepared.environment_archive
    assert environment_archive is not None
    assert not (environment_archive.parent / "editable-snapshot.tar.gz").exists()
    assert manifest["worker_python"] == "./worker-env/bin/python"


def test_transfer_prefix_environment_snapshots_multiple_editables(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prefix = tmp_path / "prefix"
    (prefix / "bin").mkdir(parents=True)
    (prefix / "bin" / "python").write_text("", encoding="utf-8")
    sources = [tmp_path / "flow", tmp_path / "workshop"]
    for source in sources:
        source.mkdir()
    editables = [
        EditableDistribution("fasthep-flow", "1.0.0", sources[0]),
        EditableDistribution("fasthep-workshop", "1.0.0", sources[1]),
    ]
    calls: dict[str, Any] = {}

    monkeypatch.setattr("fasthep_distributed._dask._worker_env.sys.prefix", str(prefix))
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.pack_relocatable_prefix",
        lambda prefix, output: output.write_text("archive", encoding="utf-8") or output,
    )
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.discover_editable_distributions",
        lambda prefix: editables,
    )
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.required_fasthep_imports",
        lambda prefix, editables: ["distributed", "hepflow", "fasthep_workshop"],
    )
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.verify_source_prefix_imports",
        lambda prefix, *, required_imports: None,
    )
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.installed_package_records",
        lambda prefix: [],
    )

    def fake_snapshot(
        editables: list[EditableDistribution],
        *,
        output_file: Path,
    ) -> EditableSnapshot:
        output_file.write_text("snapshot", encoding="utf-8")
        return EditableSnapshot(
            archive=output_file,
            manifest_entries=[
                {
                    "name": item.name,
                    "version": item.version,
                    "source_path": str(item.source_path),
                    "snapshot": {"path": str(output_file), "size": 8, "sha256": "abc"},
                    "vcs": {"revision": "abc123", "dirty": True},
                }
                for item in editables
            ],
        )

    def fake_validate(archive_path: Path, **kwargs: Any) -> None:
        calls["validate"] = kwargs

    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.build_editable_snapshot",
        fake_snapshot,
    )
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.validate_packed_prefix_archive",
        fake_validate,
    )

    prepared = prepare_worker_environment(
        {
            "staging": {"mode": "transfer"},
            "environment": {"type": "packed-pixi", "mode": "prefix"},
        },
        build_paths=BuildPaths(root=tmp_path / "build"),
    )

    assert prepared is not None
    assert prepared.editable_snapshot_archive is not None
    assert prepared.editable_snapshot_archive.name == "editable-snapshot.tar.gz"
    assert calls["validate"]["editable_snapshot_archive"] == (
        prepared.editable_snapshot_archive
    )
    manifest = json.loads(prepared.environment_manifest.read_text(encoding="utf-8"))
    assert [item["name"] for item in manifest["editables"]] == [
        "fasthep-flow",
        "fasthep-workshop",
    ]
    assert manifest["editable_snapshot"]["sha256"]
    environment_archive = prepared.environment_archive
    assert environment_archive is not None
    assert manifest["environment_id"] == environment_archive.parent.name


def test_shared_prefix_environment_uses_shared_editable_paths_without_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prefix = tmp_path / "prefix"
    source = tmp_path / "flow"
    (prefix / "bin").mkdir(parents=True)
    (prefix / "bin" / "python").write_text("", encoding="utf-8")
    source.mkdir()
    editables = [EditableDistribution("fasthep-flow", "1.0.0", source)]
    calls: dict[str, Any] = {}

    monkeypatch.setattr("fasthep_distributed._dask._worker_env.sys.prefix", str(prefix))
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.pack_relocatable_prefix",
        lambda prefix, output: output.write_text("archive", encoding="utf-8") or output,
    )
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.discover_editable_distributions",
        lambda prefix: editables,
    )
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.required_fasthep_imports",
        lambda prefix, editables: ["distributed", "hepflow"],
    )
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.verify_source_prefix_imports",
        lambda prefix, *, required_imports: None,
    )
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.installed_package_records",
        lambda prefix: [],
    )
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.vcs_state", lambda path: None
    )

    def fail_snapshot(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("shared mode must not snapshot editables")

    def fake_validate(archive_path: Path, **kwargs: Any) -> None:
        calls["validate"] = kwargs

    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.build_editable_snapshot",
        fail_snapshot,
    )
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.validate_packed_prefix_archive",
        fake_validate,
    )

    prepared = prepare_worker_environment(
        {"environment": {"type": "packed-pixi", "mode": "prefix"}},
        build_paths=BuildPaths(root=tmp_path / "build"),
    )

    assert prepared is not None
    assert prepared.editable_snapshot_archive is None
    assert calls["validate"]["shared_pythonpath"] == [source]
    assert prepared.bootstrap_script is not None
    assert str(source) in prepared.bootstrap_script.read_text(encoding="utf-8")


def test_transfer_prefix_environment_fails_before_submit_when_snapshot_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prefix = tmp_path / "prefix"
    source = tmp_path / "flow"
    (prefix / "bin").mkdir(parents=True)
    (prefix / "bin" / "python").write_text("", encoding="utf-8")
    source.mkdir()
    monkeypatch.setattr("fasthep_distributed._dask._worker_env.sys.prefix", str(prefix))
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.discover_editable_distributions",
        lambda prefix: [EditableDistribution("fasthep-flow", "1.0.0", source)],
    )
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.required_fasthep_imports",
        lambda prefix, editables: ["distributed", "hepflow"],
    )
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.verify_source_prefix_imports",
        lambda prefix, *, required_imports: None,
    )
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.build_editable_snapshot",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("pip failed")),
    )

    with pytest.raises(RuntimeError, match="pip failed"):
        prepare_worker_environment(
            {
                "staging": {"mode": "transfer"},
                "environment": {"type": "packed-pixi", "mode": "prefix"},
            },
            build_paths=BuildPaths(root=tmp_path / "build"),
        )


def test_verify_source_prefix_imports_fails_before_submit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prefix = tmp_path / "prefix"
    (prefix / "bin").mkdir(parents=True)
    (prefix / "bin" / "python").write_text("", encoding="utf-8")

    def fake_run(*args: Any, **kwargs: Any) -> None:
        raise subprocess.CalledProcessError(1, args[0], stderr="no module")

    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.subprocess.run", fake_run
    )

    with pytest.raises(RuntimeError, match="failed worker import preflight"):
        verify_source_prefix_imports(prefix, required_imports=["distributed"])


def test_validate_packed_prefix_archive_runs_unpack_and_imports(tmp_path: Path) -> None:
    source = tmp_path / "src"
    bin_dir = source / "bin"
    bin_dir.mkdir(parents=True)
    for name in ["conda-unpack", "python-shim"]:
        script = bin_dir / name
        script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        script.chmod(0o755)
    (bin_dir / "python").symlink_to("python-shim")
    archive = tmp_path / "prefix.tar.gz"
    with tarfile.open(archive, "w:gz") as handle:
        handle.add(source / "bin", arcname="bin")

    validate_packed_prefix_archive(archive, required_imports=["distributed", "hepflow"])


def test_validate_packed_prefix_archive_rejects_path_traversal(
    tmp_path: Path,
) -> None:
    archive = tmp_path / "prefix.tar.gz"
    payload = b"escape"
    info = tarfile.TarInfo("../escaped.txt")
    info.size = len(payload)
    with tarfile.open(archive, "w:gz") as handle:
        handle.addfile(info, io.BytesIO(payload))

    with pytest.raises(RuntimeError, match="failed local unpack/import preflight"):
        validate_packed_prefix_archive(archive, required_imports=["distributed"])

    assert not (tmp_path / "escaped.txt").exists()


def test_validate_packed_prefix_archive_uses_snapshot_pythonpath(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "src"
    bin_dir = source / "bin"
    bin_dir.mkdir(parents=True)
    for name in ["conda-unpack", "python"]:
        script = bin_dir / name
        script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        script.chmod(0o755)
    archive = tmp_path / "prefix.tar.gz"
    with tarfile.open(archive, "w:gz") as handle:
        handle.add(source / "bin", arcname="bin")
    snapshot_source = tmp_path / "snapshot-source"
    snapshot_source.mkdir()
    (snapshot_source / "marker.py").write_text("", encoding="utf-8")
    snapshot = tmp_path / "editable-snapshot.tar.gz"
    with tarfile.open(snapshot, "w:gz") as handle:
        handle.add(snapshot_source / "marker.py", arcname="marker.py")

    calls: list[dict[str, Any]] = []
    real_run = subprocess.run

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append({"cmd": cmd, "env": kwargs.get("env")})
        return real_run(cmd, **kwargs)

    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.subprocess.run", fake_run
    )

    validate_packed_prefix_archive(
        archive,
        editable_snapshot_archive=snapshot,
        required_imports=["distributed"],
    )

    assert any(
        call["env"] and "editable-snapshot" in call["env"].get("PYTHONPATH", "")
        for call in calls
    )


def test_shared_staging_transfers_no_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prefix = tmp_path / "prefix"
    (prefix / "bin").mkdir(parents=True)
    (prefix / "bin" / "python").write_text("", encoding="utf-8")
    monkeypatch.setattr("fasthep_distributed._dask._worker_env.sys.prefix", str(prefix))
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.pack_relocatable_prefix",
        lambda prefix, output: output.write_text("archive", encoding="utf-8") or output,
    )
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.discover_editable_distributions",
        lambda prefix: [],
    )
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.required_fasthep_imports",
        lambda prefix, editables: ["distributed", "hepflow"],
    )
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.verify_source_prefix_imports",
        lambda prefix, *, required_imports: None,
    )
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.validate_packed_prefix_archive",
        lambda archive_path, **kwargs: None,
    )
    prepared = prepare_worker_environment(
        {
            "environment": {
                "type": "packed-pixi",
                "mode": "prefix",
            }
        },
        build_paths=BuildPaths(root=tmp_path / "build"),
    )

    staged = prepare_staged_execution_files(
        prepared,
        build_paths=BuildPaths(root=tmp_path / "build"),
        staging={"mode": "shared"},
    )

    assert staged is not None
    assert staged.transfer_files == []
    assert "FASTHEP_ENV_ARCHIVE=" in staged.bootstrap_commands[1]


def test_transfer_staging_creates_compile_environment_snapshot_manifest(
    tmp_path: Path,
) -> None:
    build_paths = BuildPaths(root=tmp_path / "build")
    build_paths.compile_dir().mkdir(parents=True)
    for name in ["plan.yaml", "normalized.yaml", "deps.yaml"]:
        build_paths.compile_file(name).write_text(name, encoding="utf-8")
    env_dir = build_paths.worker_environments_dir() / "env"
    env_dir.mkdir(parents=True)
    archive = env_dir / "prefix.tar.gz"
    snapshot = env_dir / "editable-snapshot.tar.gz"
    bootstrap = env_dir / "bootstrap.sh"
    archive.write_text("archive", encoding="utf-8")
    snapshot.write_text("snapshot", encoding="utf-8")
    bootstrap.write_text("bootstrap", encoding="utf-8")
    manifest = env_dir / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    prepared = PreparedWorkerEnvironment(
        python="./worker-env/bin/python",
        bootstrap_commands=[],
        transfer_files=[],
        env={},
        environment_manifest=manifest,
        environment_archive=archive,
        bootstrap_script=bootstrap,
        editable_snapshot_archive=snapshot,
    )

    staged = prepare_staged_execution_files(
        prepared,
        build_paths=build_paths,
        staging={"mode": "transfer"},
    )

    assert staged is not None
    names = {path.name for path in staged.transfer_files}
    assert names == {
        "compile.tar.gz",
        "prefix.tar.gz",
        "editable-snapshot.tar.gz",
        "bootstrap.sh",
    }
    assert staged.bootstrap_commands[:3] == [
        "set -e",
        "mkdir -p compile",
        "tar -xzf compile.tar.gz -C compile",
    ]
    assert all(not Path(item).is_absolute() for item in staged.bootstrap_commands)
    payload = json.loads(staged.manifest.read_text(encoding="utf-8"))
    assert payload["compile"]["sha256"]
    assert payload["environment"]["sha256"]
    assert payload["editable_snapshot"]["sha256"]


def test_verify_transfer_files_fails_before_submit(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Staged transfer input does not exist"):
        verify_transfer_files([tmp_path / "missing.tar.gz"])


def _pool_config() -> dict[str, dict[str, Any]]:
    return {
        "default": {
            "workers": 2,
            "job_kwargs": {
                "cores": 1,
                "memory": "4GB",
                "disk": "10GB",
                "resources": {"resource.default": 1},
            },
        },
        "high_memory": {
            "workers": 1,
            "job_kwargs": {
                "cores": 2,
                "memory": "32GB",
                "disk": "20GB",
                "resources": {"resource.high_memory": 1},
            },
        },
    }


def _htcondor_job_script(tmp_path: Path, **kwargs: Any) -> str:
    pytest.importorskip("dask_jobqueue")
    job_cls = DaskPooledHTCondorCluster.resolve_job_cls()
    job = job_cls(
        scheduler="tcp://127.0.0.1:8786",
        name="worker-0",
        cores=1,
        memory="2GB",
        disk="1GB",
        log_directory=str(tmp_path / "logs"),
        **kwargs,
    )
    return cast("str", job.job_script())


def test_htcondor_job_script_does_not_stream_output(tmp_path: Path) -> None:
    script = _htcondor_job_script(tmp_path)

    assert "stream_" not in script.lower()
    assert f"LogDirectory = {tmp_path / 'logs'}" in script
    assert "Output = $(LogDirectory)/worker-" in script


def test_htcondor_job_script_streaming_is_explicit_opt_in(tmp_path: Path) -> None:
    script = _htcondor_job_script(
        tmp_path, job_extra_directives={"Stream_Output": "True"}
    )

    assert "Stream_Output = True" in script
    assert "stream_error" not in script.lower()


def _fake_shared_prefix(tmp_path: Path) -> Path:
    prefix = tmp_path / "shared" / "env"
    (prefix / "bin").mkdir(parents=True)
    python = prefix / "bin" / "python"
    python.write_text("", encoding="utf-8")
    python.chmod(0o755)
    return prefix


def _patch_shared_prefix_checks(
    monkeypatch: pytest.MonkeyPatch,
    editables: list[EditableDistribution] | None = None,
) -> list[list[str]]:
    verified: list[list[str]] = []
    # pytest's tmp_path is under /tmp, which the check rightly rejects.
    monkeypatch.setattr("fasthep_distributed._dask._worker_env._NODE_LOCAL_ROOTS", ())
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.discover_editable_distributions",
        lambda prefix: list(editables or []),
    )
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.required_fasthep_imports",
        lambda prefix, editables: ["distributed", "hepflow"],
    )
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.verify_source_prefix_imports",
        lambda prefix, *, required_imports: verified.append(required_imports),
    )
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.installed_package_records",
        lambda prefix: [{"name": "fasthep-flow", "version": "1.0.0", "editable": True}],
    )
    return verified


def test_shared_prefix_environment_uses_prefix_python_without_transfers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prefix = _fake_shared_prefix(tmp_path)
    source = tmp_path / "shared" / "src" / "flow"
    source.mkdir(parents=True)
    verified = _patch_shared_prefix_checks(
        monkeypatch,
        [
            EditableDistribution(
                name="fasthep-flow", version="1.0.0", source_path=source
            )
        ],
    )

    prepared = prepare_worker_environment(
        {"environment": {"type": "shared-prefix", "prefix": str(prefix)}},
        build_paths=BuildPaths(root=tmp_path / "build"),
    )

    assert prepared is not None
    assert prepared.python == str(prefix / "bin" / "python")
    assert prepared.transfer_files == []
    assert prepared.environment_archive is None
    assert verified == [["distributed", "hepflow"]]
    script = "\n".join(prepared.bootstrap_commands)
    # dask-jobqueue joins the prologue with "; ": every command must stand alone.
    joined = "; ".join(prepared.bootstrap_commands)
    assert all("\n" not in command for command in prepared.bootstrap_commands)
    assert subprocess.run(["bash", "-n", "-c", joined], check=False).returncode == 0
    assert f"export PATH='{prefix / 'bin'}'" in script
    assert "distributed.cli.dask_worker --help" in script
    assert "importlib.import_module" in script
    manifest = json.loads(prepared.environment_manifest.read_text(encoding="utf-8"))
    assert manifest["type"] == "shared-prefix"
    assert manifest["prefix"] == str(prefix)
    assert manifest["worker_python"] == str(prefix / "bin" / "python")
    assert manifest["editables"][0]["source_path"] == str(source)
    assert "vcs" in manifest["editables"][0]


def test_shared_prefix_current_uses_active_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prefix = _fake_shared_prefix(tmp_path)
    _patch_shared_prefix_checks(monkeypatch)
    monkeypatch.setattr("fasthep_distributed._dask._worker_env.sys.prefix", str(prefix))

    prepared = prepare_shared_prefix_environment(
        "current", staging_mode="shared", build_paths=BuildPaths(root=tmp_path / "b")
    )

    assert prepared.python == str(prefix.resolve() / "bin" / "python")


@pytest.mark.parametrize(
    ("make_prefix", "error", "message"),
    [
        (lambda p: p / "missing", FileNotFoundError, "does not exist"),
        (lambda p: p, FileNotFoundError, "no executable Python"),
    ],
)
def test_shared_prefix_rejects_missing_or_unusable_prefix(
    tmp_path: Path,
    make_prefix: Any,
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        prepare_shared_prefix_environment(
            str(make_prefix(tmp_path)),
            staging_mode="shared",
            build_paths=BuildPaths(root=tmp_path / "build"),
        )


def test_shared_prefix_rejects_node_local_prefix_and_editables(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    local = _fake_shared_prefix(tmp_path)
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env._NODE_LOCAL_ROOTS", (tmp_path,)
    )
    with pytest.raises(ValueError, match="local to each node"):
        prepare_shared_prefix_environment(
            str(local),
            staging_mode="shared",
            build_paths=BuildPaths(root=tmp_path / "b"),
        )

    source = tmp_path / "src" / "flow"
    source.mkdir(parents=True)
    _patch_shared_prefix_checks(
        monkeypatch,
        [EditableDistribution(name="fasthep-flow", version="1", source_path=source)],
    )
    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env._NODE_LOCAL_ROOTS", (tmp_path / "src",)
    )
    with pytest.raises(ValueError, match="editable fasthep-flow"):
        prepare_shared_prefix_environment(
            str(local),
            staging_mode="shared",
            build_paths=BuildPaths(root=tmp_path / "b"),
        )


def test_shared_prefix_fails_before_submit_when_imports_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prefix = _fake_shared_prefix(tmp_path)
    _patch_shared_prefix_checks(monkeypatch)

    def fail(prefix: Path, *, required_imports: list[str]) -> None:
        raise RuntimeError("failed worker import preflight")

    monkeypatch.setattr(
        "fasthep_distributed._dask._worker_env.verify_source_prefix_imports", fail
    )

    with pytest.raises(RuntimeError, match="failed worker import preflight"):
        prepare_shared_prefix_environment(
            str(prefix),
            staging_mode="shared",
            build_paths=BuildPaths(root=tmp_path / "b"),
        )


def test_shared_prefix_requires_shared_staging(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"staging\.mode 'shared'"):
        prepare_worker_environment(
            {
                "environment": {"type": "shared-prefix", "prefix": str(tmp_path)},
                "staging": {"mode": "transfer"},
            },
            build_paths=BuildPaths(root=tmp_path / "build"),
        )


def test_pooled_cluster_worker_names_carry_the_name_prefix() -> None:
    cluster = FakePooledCluster(pools=_pool_config(), name_prefix="run-a-", start=False)

    assert sorted(cluster.worker_spec) == [
        "run-a-default-0",
        "run-a-default-1",
        "run-a-high_memory-0",
    ]
    assert cluster._worker_pool["run-a-default-0"] == "default"


def test_pooled_cluster_worker_names_are_unchanged_without_a_prefix() -> None:
    cluster = FakePooledCluster(pools=_pool_config(), start=False)

    assert "default-0" in cluster.worker_spec
