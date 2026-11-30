import asyncio

import numpy as np
import pytest
import sparse_embedding as se
from fluxway.common.tensor_backend import HybridBackend

from flare.runtime.sparse_batch import accumulate_native_batches, lookup_native_batches


@pytest.mark.parametrize("limit", [1, 7, 64, 0])
def test_native_chunks_preserve_lookup_order_and_three_step_adam(limit):
    async def run():
        backend = HybridBackend(default_device="cpu", enable_numba_jit=False)
        stores = [
            se.EmbeddingStore(
                se.EmbeddingConfig(dims=[4], thread_budget=2, storage=se.MemoryOnly()),
                initializer_config=se.Zeros(),
                optimizer_config=se.Adam(lr=0.01),
            )
            for _ in range(2)
        ]
        rng = np.random.default_rng(91)
        # Duplicated keys span chunk boundaries; preserve their summed gradients.
        batches = [rng.integers(0, 31, size=93, dtype=np.int64) for _ in range(3)]
        for keys in batches:
            # A transport import may have an immutable base, so lookup's
            # prepared view must not make the cached original key array writable.
            keys = np.frombuffer(keys.tobytes(), dtype=np.int64)
            gradient = rng.normal(size=(len(keys), 4)).astype(np.float32)
            for store, chunk in zip(stores, (0, limit), strict=True):
                out = await lookup_native_batches(store, keys, 4, chunk, backend)
                np.testing.assert_array_equal(out, 0)
                assert not keys.flags.writeable
                await accumulate_native_batches(store, keys, gradient, chunk)
        for store in stores:
            await store.async_optimizer_step(3)
        selected = np.arange(31, dtype=np.int64)[::-1].copy()
        values = [
            await lookup_native_batches(store, selected, 4, chunk, backend)
            for store, chunk in zip(stores, (0, limit), strict=True)
        ]
        np.testing.assert_allclose(values[0], values[1], atol=2e-6, rtol=1e-5)
        for key in ("values", "optimizer_states", "steps"):

            def rows(store, field=key):
                result = {}
                for page in store.export_page_images():
                    keys = np.asarray(page["keys"])
                    data = np.asarray(page[field]).reshape(len(keys), -1)
                    result.update(
                        {int(k): row.copy() for k, row in zip(keys, data, strict=True)}
                    )
                return np.stack([result[k] for k in sorted(result)])

            np.testing.assert_allclose(
                rows(stores[0]), rows(stores[1]), atol=2e-6, rtol=1e-5
            )
        empty = await lookup_native_batches(
            stores[0], np.empty(0, dtype=np.int64), 4, limit, backend
        )
        assert empty.shape == (0, 4)

    asyncio.run(run())


def test_native_cpu_chunks_preserve_domain_with_cuda_backend_default():
    cp = pytest.importorskip("cupy")
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip("CUDA device required")

    async def run():
        backend = HybridBackend(default_device="cuda", enable_numba_jit=False)
        store = se.EmbeddingStore(
            se.EmbeddingConfig(dims=[4], thread_budget=2, storage=se.MemoryOnly()),
            initializer_config=se.Zeros(),
            optimizer_config=se.Adam(lr=0.1),
        )
        keys = np.arange(37, dtype=np.int64)
        output = await lookup_native_batches(store, keys, 4, 7, backend)
        assert isinstance(output, np.ndarray)
        # The installed native store is CPU-only. Preserve that contract and
        # propagate unsupported-device errors instead of adding host copies.
        with pytest.raises(ValueError, match="only CPU tensors"):
            await accumulate_native_batches(
                store, keys, cp.ones((37, 4), cp.float32), 7
            )
        await accumulate_native_batches(store, keys, np.ones((37, 4), np.float32), 7)
        await store.async_optimizer_step(1)
        output = await lookup_native_batches(store, keys, 4, 7, backend)
        np.testing.assert_allclose(output, -0.1, rtol=1e-5)

    asyncio.run(run())


def test_unsplit_lookup_with_bounded_gradients_preserves_frequency_adam_state():
    async def run():
        backend = HybridBackend(default_device="cpu", enable_numba_jit=False)
        stores = [
            se.EmbeddingStore(
                se.EmbeddingConfig(dims=[4], thread_budget=2, storage=se.MemoryOnly()),
                initializer_config=se.Zeros(),
                optimizer_config=se.Adam(
                    lr=0.01, dynamic_lr_policy=se.CosineFrequencyLrPolicy()
                ),
                score_policy="lfu",
            )
            for _ in range(2)
        ]
        rng = np.random.default_rng(105)
        # Each step mixes old/new keys and duplicates spanning chunk boundaries.
        for start in (0, 5, 10):
            keys = np.frombuffer(
                rng.integers(start, start + 23, 113, dtype=np.int64).tobytes(),
                dtype=np.int64,
            )
            grads = rng.normal(size=(len(keys), 4)).astype(np.float32)
            outputs = []
            for store, lookup_limit in zip(stores, (7, 0), strict=True):
                outputs.append(
                    await lookup_native_batches(store, keys, 4, lookup_limit, backend)
                )
                await accumulate_native_batches(store, keys, grads, 7)
            np.testing.assert_array_equal(outputs[0], outputs[1])
            assert not keys.flags.writeable
        for store in stores:
            await store.async_optimizer_step(3)

        def rows(store):
            return {
                int(key): tuple(
                    np.asarray(page[field]).reshape(len(page["keys"]), -1)[i].copy()
                    for field in ("values", "optimizer_states", "steps", "scores")
                )
                for page in store.export_page_images()
                for i, key in enumerate(page["keys"])
            }

        before, after = map(rows, stores)
        assert before.keys() == after.keys()
        for key in before:
            for expected, observed in zip(before[key], after[key], strict=True):
                np.testing.assert_allclose(observed, expected, rtol=1e-5, atol=2e-6)

    asyncio.run(run())
