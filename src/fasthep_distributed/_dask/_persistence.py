"""Product persistence on the Dask backend (fasthep-flow ``persistence.md``).

Flow's ``PartitionPersistence`` does the work: workers persist the boundary products of their
partition with it; the client reuses published sets before it submits tasks.
The persistence root must be on a filesystem the workers and the client share: batch
strategies need an absolute ``root``, remote roots are refused, and delivery of persisted
sets to EOS is not part of this stage.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from hepflow.model.persistence import PersistenceSettings
from hepflow.model.plan import ExecutionPartition
from hepflow.runtime.hooks.manager import HookManager
from hepflow.runtime.persistence.save import persistence_root
from hepflow.runtime.persistence.session import PartitionPersistence
from hepflow.runtime.provenance import ProvenanceRecorder

from fasthep_distributed._dask._worker_env import _NODE_LOCAL_ROOTS

_BATCH_STRATEGIES = {"htcondor", "slurm"}


def validate_persistence(execution: Mapping[str, Any], strategy: str) -> None:
    """Refuse a persistence setting the backend cannot honour, before any cluster starts."""
    settings = PersistenceSettings.from_execution(execution)
    if settings.mode == "off":
        return
    # remote URIs and file:// roots naming a host raise here
    root = persistence_root(settings, ".")
    if strategy not in _BATCH_STRATEGIES:
        return
    if settings.root is None or not root.is_absolute():
        raise ValueError(
            f"execution.persistence on the {strategy} strategy needs an absolute root "
            "on a filesystem shared with the client (execution.persistence.root); "
            f"got {settings.root!r}"
        )
    resolved = root.resolve()
    for local in _NODE_LOCAL_ROOTS:
        if resolved == local or local in resolved.parents:
            raise ValueError(
                f"execution.persistence.root {settings.root!r} is under {local}, which is "
                f"node-local on the {strategy} strategy: workers would each publish "
                "to their own copy. Use a path on a shared filesystem."
            )


def restored_task_result(
    persistence: PartitionPersistence, partition: ExecutionPartition
) -> dict[str, Any] | None:
    """A task result for a partition whose products are published, else ``None``."""
    scratch = ProvenanceRecorder()
    products = persistence.reuse(partition, store=scratch.store)
    if products is None:
        return None
    # the stored share of hook results, as a worker would have returned it (calls stay 0)
    hooks = HookManager.from_plan(persistence.plan)
    for product in products[:1]:
        hooks.restore_results(list(product.metadata.get("hook_results") or []))
    return {
        "value_store": {product.key(): product.value for product in products},
        "warnings": [],
        "hooks": hooks.usage_summary(),
        "provenance_operations": scratch.operation_records(),
        "provenance_resources": scratch.store.serialise_resources(),
    }
