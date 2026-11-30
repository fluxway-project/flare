"""Bound individual native calls without changing optimizer commit windows."""

from typing import Any

from fluxway.common.tensor_backend import prepare_dlpack_input


def native_key_slices(count: int, limit: int):
    if type(limit) is not int or limit < 0:
        raise ValueError("sparse_native_batch_keys must be a non-negative integer")
    width = limit or max(count, 1)
    for start in range(0, max(count, 1), width):
        yield slice(start, min(start + width, count))


async def lookup_native_batches(
    store: Any, keys: Any, dim: int, limit: int, backend: Any
):
    if not limit or keys.size <= limit:
        values, _ = await store.async_lookup_or_insert(prepare_dlpack_input(keys), dim)
        return backend.from_dlpack(values).reshape((-1, dim))
    output = None
    for selection in native_key_slices(keys.size, limit):
        values, _ = await store.async_lookup_or_insert(
            prepare_dlpack_input(keys[selection]), dim
        )
        chunk = backend.from_dlpack(values).reshape((-1, dim))
        if output is None:
            # Native CPU results remain on CPU even in a CUDA-default hybrid
            # backend. Match the actual result, as the unsplit path does.
            device = "cuda" if hasattr(chunk, "__cuda_array_interface__") else "cpu"
            output = backend.zeros((keys.size, dim), dtype=chunk.dtype, device=device)
        output[selection] = chunk
        del chunk, values
    return output


async def accumulate_native_batches(store: Any, keys: Any, gradients: Any, limit: int):
    # Each call completes before the next begins. A single optimizer_step still
    # follows the original three-microstep accumulation window.
    rows = gradients.reshape((keys.size, -1)) if keys.size else gradients
    for selection in native_key_slices(keys.size, limit):
        await store.async_accumulate_gradients(
            prepare_dlpack_input(keys[selection]),
            prepare_dlpack_input(rows[selection]),
        )
