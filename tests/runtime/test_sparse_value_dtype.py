import asyncio
from dataclasses import fields
from types import SimpleNamespace

import numpy as np
import pytest
import sparse_embedding as se
from fluxway.common.resource_registry import ResourceRegistry, bind_resource_registry
from fluxway.common.tensor_backend import HybridBackend
from fluxway.common.types.checkpoint import (
    CheckpointCommitPermit,
    CheckpointComponentPublication,
    CheckpointCut,
    CheckpointObjectRecord,
    CheckpointObjectRef,
    CheckpointRuntime,
    CheckpointRuntimeRole,
    CommitSaveSession,
    RestoreSession,
    SaveSession,
    TopologySnapshot,
)
from fluxway.common.types.tensor import TransportTensor
from sparse_embedding.checkpoint import (
    CheckpointSaveMode,
    DTypeCastPolicy,
    LocalLanceStorage,
    PartitionSpec,
    RestorePlan,
    SparseCheckpoint,
)

from flare.runtime.fluxway.checkpoint.sparse import _RetryingSparseCheckpointComponent
from flare.runtime.fluxway.workers import dynamic_embedding
from flare.runtime.sparse_store import SparseStoreConfig
from flare.training.components.sparse_table.contracts import SparseOptimizerConfig


def store(dtype, dims=(4,), **storage):
    return se.EmbeddingStore(
        se.EmbeddingConfig(
            dims=list(dims),
            thread_budget=2,
            value_dtype=dtype,
            optimizer_dtype="float32",
            gradient_dtype="float32",
            **(storage or {"storage": se.MemoryOnly()}),
        ),
        initializer_config=se.Zeros(),
        optimizer_config=se.Adam(lr=0.01),
        score_policy="lfu",
    )


def rows(native):
    result = {}
    for page in native.export_page_images():
        keys = page["keys"]
        fields = [
            np.asarray(page[field]).reshape(len(keys), -1)
            for field in ("values", "optimizer_states", "steps", "scores")
        ]
        result.update(zip(keys, zip(*fields, strict=True), strict=True))
    return result


def assert_rows_equal(a, b):
    assert a.keys() == b.keys()
    for key in a:
        for expected, observed in zip(a[key], b[key], strict=True):
            np.testing.assert_array_equal(observed, expected)


def fp32_store(tmp_path, dims=(4,)):
    config = SparseStoreConfig(
        dims=dims,
        thread_budget=2,
        key_dtype="int64",
        storage={"sparse_storage_spill_dir": str(tmp_path / "spill")},
        optimizer=SparseOptimizerConfig(),
    )
    return config.create("float32", group="test")


def owner(tmp_path, value_dtype="float32"):
    class Bound(dynamic_embedding.DynamicSparseEmbeddingSPMD):
        _factory_assignment_spec = PartitionSpec.modulo()
        _factory_resource_id = "test.assignment"
        _factory_thread_budget = 2

    with bind_resource_registry(ResourceRegistry()):
        result = Bound(
            "test",
            {
                "emb_dims": [4],
                "value_dtype": value_dtype,
                "lookup_dtype": "float16",
                "gradient_dtype": "float32",
                "gradient_transport_dtype": "bfloat16",
                "optimizer_dtype": "float32",
                "grad_accum_steps": 3,
                "key_dtype": "int64",
                "optimizer_enabled": True,
                "sparse_optimizer": SparseOptimizerConfig(),
                "sparse_reserve_capacity": 0,
                "sparse_storage_spill_dir": str(tmp_path / "spill"),
            },
            SimpleNamespace,
        )
    return result


def test_widening_preserves_committed_state_and_full_checkpoint(tmp_path):
    dims = (128, 352)
    source, target = store("float16", dims), fp32_store(tmp_path, dims)
    storage = LocalLanceStorage(tmp_path / "checkpoint")
    try:
        checkpoint = SparseCheckpoint(storage)
        for dim in dims:
            keys = np.arange(dim * 100, dim * 100 + 8300, dtype=np.int64)
            source.lookup_or_insert(keys, dim)
            source.accumulate_gradients(
                keys, np.full((len(keys), dim), 1.5, np.float32)
            )
            source.optimizer_step(1)
            source.assign_scores(keys, np.arange(len(keys), dtype=np.uint64))
        full = checkpoint.save_training_checkpoint(source, "legacy")
        source.erase(keys[1:2])
        source.lookup_or_insert(np.array([7], dtype=np.int64), 352)
        source.accumulate_gradients(keys[3:4], np.full((1, 352), 3, np.float32))
        source.optimizer_step(1)
        delta = checkpoint.save_training_checkpoint(
            source,
            "legacy",
            mode=CheckpointSaveMode.INCREMENTAL,
            parent_handle=full.handle,
        )
        plan = RestorePlan.from_partition(
            PartitionSpec.modulo(),
            2,
            1,
            key_dtype="int64",
            embedding_cast_policy=DTypeCastPolicy.SAFE,
        )
        expected = {key: row for key, row in rows(source).items() if key % 2 == 1}
        storage.load_component_checkpoint(target, delta.handle, plan.encode())
        assert_rows_equal(expected, rows(target))
        assert target.checkpoint_requires_full()
        saved = checkpoint.save_training_checkpoint(target, "promoted")
        restored = store("float32", dims)
        checkpoint.load_training_checkpoint(
            restored,
            saved.handle,
            RestorePlan.from_partition(PartitionSpec.modulo(), 1, 0, key_dtype="int64"),
        )
        assert_rows_equal(expected, rows(restored))
        # Large and small gradients survive native accumulation after restore.
        gradient = np.full((1, 352), 1e-10, np.float32)
        gradient[0, 0] = 65536
        for native in (target, restored):
            for _ in range(3):
                native.accumulate_gradients(np.array([7], dtype=np.int64), gradient)
            native.optimizer_step(3)
        assert_rows_equal(rows(target), rows(restored))
        assert all(
            np.isfinite(field).all() for row in rows(target).values() for field in row
        )
    finally:
        storage.close()


def test_full_checkpoint_restores_after_sdk_reclaims_previous_chain(tmp_path):
    source = store("float32")
    keys = np.asarray([1, 7], dtype=np.int64)
    source.lookup_or_insert(keys, 4)
    storage = LocalLanceStorage(tmp_path / "chain")
    try:
        checkpoint = SparseCheckpoint(storage)
        full = checkpoint.save_training_checkpoint(source, "training")
        source.accumulate_gradients(keys, np.ones((2, 4), np.float32))
        source.optimizer_step(1)
        incremental = checkpoint.save_training_checkpoint(
            source, "training", parent_handle=full.handle
        )
        source.erase(keys[:1])
        source.accumulate_gradients(keys[1:], np.full((1, 4), 2, np.float32))
        source.optimizer_step(1)
        weights = tmp_path / "weights"
        weights.mkdir()
        latest = checkpoint.save_training_checkpoint(
            source,
            "training",
            mode=CheckpointSaveMode.FULL,
            publish_weight_path=weights,
        )
        with storage.exclusive_recovery():
            # The first sweep can reclaim the child while its parent is still
            # protected by the reference set captured at the start of that sweep.
            storage.reclaim()
            storage.reclaim()
        for prior in (full, incremental):
            with pytest.raises(LookupError):
                storage.resolve_checkpoint_manifest(prior.handle)
        assert storage.read_published_weight_handle(weights) == latest.handle
        restored = store("float32")
        checkpoint.load_training_checkpoint(
            restored,
            latest.handle,
            RestorePlan.from_partition(PartitionSpec.modulo(), 1, 0, key_dtype="int64"),
        )
        assert_rows_equal(rows(source), rows(restored))
    finally:
        storage.close()


@pytest.mark.parametrize("value_dtype", ["float16", "float32"])
def test_sparse_lookup_dtype_is_independent_of_storage(
    tmp_path, monkeypatch, value_dtype
):
    table = owner(tmp_path, value_dtype)
    backend = HybridBackend(default_device="cpu", enable_numba_jit=False)
    monkeypatch.setattr(dynamic_embedding, "get_backend", lambda: backend)
    monkeypatch.setattr(dynamic_embedding, "require_operator_step", lambda *_: 1)
    keys = np.asarray([3], np.int64)
    table.store.lookup_or_insert(keys, 4)
    gradients = np.asarray([[65536.0, 1e-10, -65536.0, -1e-10]], np.float32)
    for _ in range(3):
        table.store.accumulate_gradients(keys, gradients)
    table.store.optimizer_step(3)
    state = rows(table.store)[3][1].reshape(-1)
    np.testing.assert_allclose(state[:4], gradients[0] * 0.1, rtol=1e-5)
    assert table.store.value_dtype() == value_dtype

    async def views():
        out = await table.lookup(unique_ids_dim4=TransportTensor(flat_values=keys))
        return out.sparse_features_test_dim_4, await table._read_embeddings_for_audit(
            keys, 4
        )

    result, audit = asyncio.run(views())
    assert result.flat_values.dtype == audit.dtype == np.dtype("float16")
    expected = rows(table.store)[3][0].astype(np.float16).reshape(1, 4)
    np.testing.assert_array_equal(result.flat_values, expected)
    np.testing.assert_array_equal(audit, expected)


def test_fluxway_restores_legacy_checkpoint_without_changing_it(tmp_path):
    source = store("float16")
    keys = np.arange(29, dtype=np.int64)
    source.lookup_or_insert(keys, 4)
    source.accumulate_gradients(keys, np.ones((len(keys), 4), np.float32))
    source.optimizer_step(1)
    expected = rows(source)
    storage = LocalLanceStorage(tmp_path / "legacy")
    checkpoint = SparseCheckpoint(storage)
    saved = checkpoint.save_training_checkpoint(source, "legacy")
    table = owner(tmp_path)
    component = _RetryingSparseCheckpointComponent(
        lambda *_: storage, lineage_name="legacy", mode=CheckpointSaveMode.INCREMENTAL
    )
    topology = TopologySnapshot(1, (), ())
    publication = CheckpointComponentPublication(
        component_id="embedding",
        shared_records=(
            CheckpointObjectRecord(
                checkpoint_objects=(
                    CheckpointObjectRef(
                        component_id="embedding",
                        checkpoint_object_id="embedding",
                        version_id=saved.version_id,
                        storage_locator=saved.handle,
                    ),
                )
            ),
        ),
    )
    session = RestoreSession(
        instance=table,
        checkpoint_id="legacy",
        cut=CheckpointCut.for_step("cut", 9),
        spmd_id="Embedding_test",
        rank=0,
        saved_topology=topology,
        restore_topology=topology,
        component_id="embedding",
        component_checkpoint=publication,
        restore_options=RestorePlan.from_partition(
            PartitionSpec.modulo(),
            1,
            0,
            key_dtype="int64",
            embedding_cast_policy=DTypeCastPolicy.SAFE,
        ).encode(),
    )

    async def restore():
        await component.open(
            CheckpointRuntime(
                role=CheckpointRuntimeRole.WORKER,
                repository_root=str(tmp_path),
                spmd_id="Embedding_test",
                rank=0,
            )
        )
        try:
            await component.restore(session)
            assert_rows_equal(expected, rows(table.store))
            assert table.store.checkpoint_requires_full()
            for generation, mode in (
                (1, "full"),
                (2, "incremental"),
            ):
                staging = tmp_path / f"staging-{generation}"
                attempt = f"attempt-{generation}"
                save = SaveSession(
                    instance=table,
                    attempt_id=attempt,
                    checkpoint_id=attempt,
                    commit_permit=CheckpointCommitPermit(attempt, generation, b"test"),
                    cut=session.cut,
                    spmd_id=session.spmd_id,
                    rank=0,
                    source_topology=topology,
                    component_id=session.component_id,
                    staging_output_path=str(staging),
                )
                await component.prepare_save(save)
                worker = await component.save(save)
                await component.finish_save(save)
                save_args = {
                    field.name: getattr(save, field.name) for field in fields(save)
                }
                publication = await component.commit_save(
                    CommitSaveSession(**save_args, worker_results={0: worker})
                )
                promoted = publication.shared_records[0].checkpoint_objects[0]
                manifest = storage.resolve_checkpoint_manifest(promoted.storage_locator)
                assert manifest["embedding_dtype"] == "float32"
                assert manifest["checkpoint_mode"] == mode
                await component.publish_save(save)
                storage.acknowledge_checkpoint(component._identity(save.commit_permit))
                assert not table.store.checkpoint_requires_full()
                table.store.lookup_or_insert(np.array([30], dtype=np.int64), 4)
            assert (
                storage.resolve_checkpoint_manifest(saved.handle)["embedding_dtype"]
                == "float16"
            )
        finally:
            await component.close()

    asyncio.run(restore())


def test_safe_widening_preserves_nonfinite_fp16_values(tmp_path):
    source, target = store("float16"), fp32_store(tmp_path)
    keys = np.asarray([1], np.int64)
    source.assign(keys, np.full((1, 4), np.nan, np.float16))
    storage = LocalLanceStorage(tmp_path / "legacy")
    try:
        checkpoint = SparseCheckpoint(storage)
        saved = checkpoint.save_training_checkpoint(source, "legacy")
        plan = RestorePlan.from_partition(
            PartitionSpec.modulo(),
            1,
            0,
            key_dtype="int64",
            embedding_cast_policy=DTypeCastPolicy.SAFE,
        )
        storage.load_component_checkpoint(target, saved.handle, plan.encode())
    finally:
        storage.close()
    assert source.total_size() == 1
    assert target.total_size() == 1
    assert np.isnan(rows(target)[1][0]).all()


@pytest.mark.parametrize(
    ("source_dtype", "source_dims", "target_dtype", "message"),
    [
        ("float16", (8,), "float32", "checkpoint specification"),
        ("float32", (4,), "float16", "lossy embedding cast"),
    ],
)
def test_safe_widening_rejects_incompatible_checkpoints(
    tmp_path, source_dtype, source_dims, target_dtype, message
):
    source = store(source_dtype, dims=source_dims)
    target = owner(tmp_path, target_dtype).store
    storage = LocalLanceStorage(tmp_path / "legacy")
    try:
        saved = SparseCheckpoint(storage).save_training_checkpoint(source, "legacy")
        plan = RestorePlan.from_partition(
            PartitionSpec.modulo(),
            1,
            0,
            key_dtype="int64",
            embedding_cast_policy=DTypeCastPolicy.SAFE,
        )
        with pytest.raises(ValueError, match=message):
            storage.load_component_checkpoint(target, saved.handle, plan.encode())
        assert target.total_size() == 0
        assert target.checkpoint_restore_is_pristine()
    finally:
        storage.close()
