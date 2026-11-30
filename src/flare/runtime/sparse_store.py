"""Native store construction for sparse training and inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import sparse_embedding as se

from flare.runtime.sparse_storage import sparse_storage_options
from flare.training.components.sparse_table.contracts import SparseOptimizerConfig


def create_sparse_optimizer(config: SparseOptimizerConfig) -> se.Optimizer:
    policy_factories = {
        "constant": se.ConstantLrPolicy,
        "sqrt_decay": se.SqrtDecayLrPolicy,
        "log_decay": se.LogDecayLrPolicy,
        "inverse_decay": se.InverseDecayLrPolicy,
        "cosine_frequency": lambda: se.CosineFrequencyLrPolicy(
            min_lr_ratio=config.cosine_min_lr_ratio,
            max_score=config.cosine_max_score,  # pyrefly: ignore [bad-argument-type]
        ),
        "custom_lut": lambda: se.CustomLutLrPolicy(lut=config.custom_lut),
    }
    try:
        dynamic_lr_policy = policy_factories[config.dynamic_lr_policy]()
    except KeyError as error:
        raise ValueError(
            f"unsupported sparse dynamic learning-rate policy "
            f"{config.dynamic_lr_policy!r}"
        ) from error
    optimizer_factories = {
        "adam": lambda: se.Adam(
            lr=config.learning_rate,
            beta1=config.beta1,
            beta2=config.beta2,
            eps=config.eps,
            weight_decay=config.weight_decay,
            dynamic_lr_policy=dynamic_lr_policy,
        ),
        "sgd": lambda: se.Sgd(
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            dynamic_lr_policy=dynamic_lr_policy,
        ),
    }
    try:
        return optimizer_factories[config.kind]()
    except KeyError as error:
        raise ValueError(f"unsupported sparse optimizer {config.kind!r}") from error


@dataclass(frozen=True, slots=True)
class SparseStoreConfig:
    dims: tuple[int, ...]
    thread_budget: int
    key_dtype: str
    storage: dict[str, Any]
    optimizer: SparseOptimizerConfig | None
    gradient_dtype: str = "float32"
    optimizer_dtype: str = "float32"

    def create(
        self,
        value_dtype: str,
        *,
        group: str,
    ) -> se.EmbeddingStore:
        """Create an empty native store; checkpoint loaders populate it separately."""
        initializer = se.Uniform(min_val=-0.01, max_val=0.01)
        kwargs = {}
        if self.optimizer is not None:
            kwargs["optimizer_config"] = create_sparse_optimizer(self.optimizer)
        return se.EmbeddingStore(
            embedding_config=se.EmbeddingConfig(
                dims=list(self.dims),
                thread_budget=self.thread_budget,
                value_dtype=value_dtype,
                gradient_dtype=self.gradient_dtype,
                optimizer_dtype=self.optimizer_dtype,
                key_dtype=self.key_dtype,
                enable_optimizer=self.optimizer is not None,
                **sparse_storage_options(self.storage, group=group),
            ),
            initializer_config=initializer,
            score_policy="lfu",
            **kwargs,
        )
