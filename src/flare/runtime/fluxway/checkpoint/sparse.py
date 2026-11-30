from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TypeVar

import pyarrow as pa
from sparse_embedding.checkpoint import CheckpointSaveMode

from fluxway.common.types.checkpoint import (
    CheckpointCommitPermit,
    SaveSession,
)
from fluxway.control_plane.checkpointer.component import CheckpointComponentRegistration
from fluxway.integrations.sparse_embedding.checkpoint import (
    LocalLanceStorageFactory,
    SparseEmbeddingCheckpointComponent,
    compact_sparse_checkpoints,
)

_ResultT = TypeVar("_ResultT")


async def _retry_arrow_invalid(
    operation: Callable[[], Awaitable[_ResultT]],
    *,
    attempts: int = 3,
    initial_delay: float = 0.2,
) -> _ResultT:
    if attempts <= 0:
        raise ValueError("attempts must be positive")
    for attempt in range(attempts):
        try:
            return await operation()
        except pa.ArrowInvalid:
            if attempt + 1 == attempts:
                raise
            await asyncio.sleep(initial_delay * (attempt + 1))
    raise AssertionError("retry loop did not return or raise")


class _RetryingSparseCheckpointComponent(SparseEmbeddingCheckpointComponent):
    """Retry transient Lance manifest reads after a concurrent publication."""

    async def publish_save(self, session: SaveSession) -> None:
        publish = super().publish_save
        await _retry_arrow_invalid(lambda: publish(session))

    async def acknowledge_save(self, permit: CheckpointCommitPermit) -> None:
        acknowledge = super().acknowledge_save
        await _retry_arrow_invalid(lambda: acknowledge(permit))


def sparse_checkpoint_registration(
    *,
    component_id: str,
    lineage_name: str,
    output_path: str | None = None,
    backend: str,
    load_optimizer_state: bool = True,
    mode: CheckpointSaveMode,
    initial_mode: CheckpointSaveMode,
    include_page_images: bool = False,
) -> CheckpointComponentRegistration:
    if backend != "lance":
        raise ValueError(
            f"unsupported sparse checkpoint backend {backend!r}; expected 'lance'"
        )
    if output_path is not None:
        prefix, _, group = output_path.partition("/")
        if prefix != "sparse" or not group or "/" in group:
            raise ValueError("sparse checkpoint output_path must be sparse/<group>")
    return _RetryingSparseCheckpointComponent(
        LocalLanceStorageFactory(),
        component_id=component_id,
        output_path=output_path,
        lineage_name=lineage_name,
        load_optimizer_state=load_optimizer_state,
        mode=mode,
        initial_mode=initial_mode,
        include_page_images=include_page_images,
    ).registration()


__all__ = [
    "LocalLanceStorageFactory",
    "SparseEmbeddingCheckpointComponent",
    "compact_sparse_checkpoints",
    "sparse_checkpoint_registration",
]
