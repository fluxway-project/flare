"""Explicit native sparse storage limits shared by training and evaluation."""

import json
import math
import tempfile
from pathlib import Path
from typing import Any


def sparse_storage_options(spec: dict[str, Any], *, group: str) -> dict[str, Any]:
    import sparse_embedding as se

    limit = spec.get("sparse_storage_memory_limit_bytes")
    spill_limit = spec.get("sparse_storage_max_spill_bytes")
    spill_root = spec.get("sparse_storage_spill_dir")
    max_pages = spec.get("sparse_storage_max_pages", 0)
    entries_per_page = spec.get("sparse_storage_entries_per_page", 0)
    target_keys = spec.get("sparse_storage_target_capacity_keys", 0)
    pressure = {
        name: spec.get(f"sparse_storage_{name}")
        for name in (
            "high_watermark",
            "low_watermark",
            "backpressure_fraction",
            "circuit_fraction",
            "epoch_stall_timeout_ms",
        )
    }
    for name, value in (("memory limit", limit), ("spill limit", spill_limit)):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
        ):
            raise ValueError(f"sparse storage {name} must be a positive integer")
    if isinstance(max_pages, bool) or not isinstance(max_pages, int) or max_pages < 0:
        raise ValueError("sparse storage max_pages must be a non-negative integer")
    if type(target_keys) is not int or target_keys < 0:
        raise ValueError("sparse storage target_capacity_keys must be non-negative")
    for name in (
        "high_watermark",
        "low_watermark",
        "backpressure_fraction",
        "circuit_fraction",
    ):
        value = pressure[name]
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 < value < 1
        ):
            raise ValueError(f"sparse storage {name} must be between zero and one")
    timeout = pressure["epoch_stall_timeout_ms"]
    if timeout is not None and (type(timeout) is not int or timeout <= 0):
        raise ValueError("sparse storage epoch_stall_timeout_ms must be positive")
    for left, right in (
        ("low_watermark", "high_watermark"),
        ("backpressure_fraction", "circuit_fraction"),
        ("circuit_fraction", "high_watermark"),
    ):
        if (
            pressure[left] is not None
            and pressure[right] is not None
            and pressure[left] >= pressure[right]
        ):
            raise ValueError(f"sparse storage requires {left} < {right}")
    if entries_per_page not in (0, 4096, 8192, 16384):
        raise ValueError(
            "sparse storage entries_per_page must be 0, 4096, 8192 or 16384"
        )
    if spill_limit is not None and spill_root is None:
        raise ValueError("sparse storage spill limit requires a spill directory")
    directory = None
    if spill_root is not None:
        root = Path(spill_root)
        root.mkdir(parents=True, exist_ok=True)
        # Separate groups, ranks, and restored actors must never share spill files.
        directory = tempfile.mkdtemp(prefix="worker-", dir=root)
    storage = se.AutoStorage(
        memory_limit_bytes=limit,
        spill_directory=directory,
        max_spill_bytes=spill_limit,
        high_watermark=pressure["high_watermark"],
        low_watermark=pressure["low_watermark"],
    )
    if any(
        pressure[name] is not None
        for name in (
            "backpressure_fraction",
            "circuit_fraction",
            "epoch_stall_timeout_ms",
        )
    ):
        from sparse_embedding._core import _StorageOptions

        storage._native = _StorageOptions.auto(
            memory_limit_bytes=limit,
            spill_directory=directory,
            max_spill_bytes=spill_limit,
            **pressure,
        )
    result = {"storage": storage}
    if max_pages or entries_per_page or target_keys:
        result["storage_tuning"] = se.StorageTuningOptions(
            max_pages=max_pages,
            entries_per_page=entries_per_page,
            calibrate_page_geometry=not bool(entries_per_page),
            target_capacity_keys=target_keys,
        )
    if limit is not None or directory is not None or max_pages:
        print(
            f"[SparseStorage] group={group} memory_limit_bytes={limit} "
            f"max_pages={max_pages} spill_directory={directory} "
            f"max_spill_bytes={spill_limit} entries_per_page={entries_per_page} "
            f"target_capacity_keys={target_keys} pressure={json.dumps(pressure)}",
            flush=True,
        )
    return result
