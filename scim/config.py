from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ResidueAccessConfig:
    """Fixed-budget residue access shared by protein-update blocks."""

    budget: float = 0.10
    selection: str = "topk"
    reuse_positions: bool = True

    def __post_init__(self) -> None:
        if not 0.0 < self.budget <= 1.0:
            raise ValueError("residue access budget must be in (0, 1]")
        if self.selection != "topk":
            raise ValueError("SCIM supports deterministic Top-K residue access")


@dataclass
class CoupledAttentionConfig:
    """Dimensions of the multiplicatively coupled residue message."""

    head_relation_dim: int = 32
    message_code_dim: int = 32

    def __post_init__(self) -> None:
        if self.head_relation_dim <= 0 or self.message_code_dim <= 0:
            raise ValueError("coupled-attention dimensions must be positive")


@dataclass
class SCIMModelConfig:
    protein_feature_dim: int = 640
    ligand_feature_dim: int = 384
    ligand_intermediate_dim: int = 512
    hidden_dim: int = 256
    num_probe_tokens: int = 16
    num_blocks: int = 10
    num_attention_heads: int = 8
    ffn_dim: int = 1024
    protein_update_frequency: int = 2
    dropout: float = 0.1
    global_protein_summary_dim: int = 32
    residue_access: ResidueAccessConfig = field(default_factory=ResidueAccessConfig)
    coupled_attention: CoupledAttentionConfig = field(
        default_factory=CoupledAttentionConfig
    )

    @property
    def protein_update_layers(self) -> tuple[int, ...]:
        return tuple(range(1, self.num_blocks + 1, self.protein_update_frequency))


@dataclass
class ObjectiveConfig:
    interaction_weight: float = 1.0
    alignment_weight: float = 1.0
    ranking_weight: float = 0.0
    ranking_margin: float = 0.1
    ranking_mode: str = "pairwise"
    ranking_temperature: float = 1.0
    ranking_label_smoothing: float = 0.0
    classification_reduction: str = "sample_mean"
    classification_label_smoothing: float = 0.0
    interaction_pool_temperature: float | None = None
    alignment_pool_temperature: float = 0.05
    alignment_loss: str = "sigmoid"
    alignment_normalization: str = "legacy_batch"


@dataclass
class SCIMConfig:
    model: SCIMModelConfig = field(default_factory=SCIMModelConfig)
    objective: ObjectiveConfig = field(default_factory=ObjectiveConfig)

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> "SCIMConfig":
        model_raw = dict(raw.get("model", {}))
        residue_access = ResidueAccessConfig(**model_raw.pop("residue_access", {}))
        coupled_attention = CoupledAttentionConfig(
            **model_raw.pop("coupled_attention", {})
        )
        return cls(
            model=SCIMModelConfig(
                residue_access=residue_access,
                coupled_attention=coupled_attention,
                **model_raw,
            ),
            objective=ObjectiveConfig(**raw.get("objective", {})),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SCIMConfig":
        return cls.from_mapping(yaml.safe_load(Path(path).read_text()) or {})
