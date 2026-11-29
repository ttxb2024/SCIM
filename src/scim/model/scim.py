from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import SCIMConfig
from .backbone import SCIMBackbone
from .layers import InteractionPredictionHead, Projection, masked_mean


@dataclass
class SCIMOutput:
    interaction_logits: torch.Tensor
    alignment_probe_embeddings: torch.Tensor
    alignment_ligand_embedding: torch.Tensor
    access_state: dict[str, torch.Tensor]
    interaction_probe_states: torch.Tensor


class SCIM(nn.Module):
    """Sparse Conditional Interaction Modeling from frozen PLM token features."""

    def __init__(self, config: SCIMConfig | None = None) -> None:
        super().__init__()
        self.config = config or SCIMConfig()
        cfg = self.config.model

        # Construction follows the validated implementation so migrated weights
        # have a one-to-one destination in the public SCIM module tree.
        self.ligand_input_projection = Projection(
            cfg.ligand_feature_dim, cfg.ligand_intermediate_dim, cfg.dropout
        )
        self.ligand_interaction_projection = Projection(
            cfg.ligand_intermediate_dim, cfg.hidden_dim, cfg.dropout
        )
        self.scim_backbone = SCIMBackbone(cfg)
        self.protein_alignment_projection = Projection(
            cfg.hidden_dim, cfg.hidden_dim, cfg.dropout
        )
        self.ligand_alignment_projection = Projection(
            cfg.ligand_intermediate_dim, cfg.hidden_dim, cfg.dropout
        )
        self.interaction_head = InteractionPredictionHead(
            cfg.hidden_dim, cfg.dropout
        )
        self.alignment_scale_log = nn.Parameter(torch.tensor(2.3026))
        self.alignment_bias = nn.Parameter(torch.tensor(-10.0))

    def forward(
        self,
        protein_features: torch.Tensor,
        protein_mask: torch.Tensor,
        ligand_features: torch.Tensor,
        ligand_mask: torch.Tensor,
        *,
        output_attentions: bool = False,
    ) -> SCIMOutput:
        alignment = self.scim_backbone.forward_alignment_pathway(
            protein_features,
            protein_mask,
            output_attentions=output_attentions,
        )
        alignment_probe_embeddings = F.normalize(
            self.protein_alignment_projection(alignment.probe_states), dim=-1
        )

        ligand_intermediate = self.ligand_input_projection(ligand_features)
        ligand_tokens = self.ligand_interaction_projection(ligand_intermediate)
        pooled_ligand = masked_mean(ligand_intermediate, ligand_mask)
        alignment_ligand_embedding = F.normalize(
            self.ligand_alignment_projection(pooled_ligand), dim=-1
        )

        interaction = self.scim_backbone.forward_interaction_pathway(
            protein_features,
            protein_mask,
            ligand_tokens,
            ligand_mask,
            output_attentions=output_attentions,
        )
        interaction_logits = self.interaction_head(
            interaction.probe_states,
            self.config.objective.interaction_pool_temperature,
        )
        return SCIMOutput(
            interaction_logits=interaction_logits,
            alignment_probe_embeddings=alignment_probe_embeddings,
            alignment_ligand_embedding=alignment_ligand_embedding,
            access_state=interaction.access_state or {},
            interaction_probe_states=interaction.probe_states,
        )

    def interaction_scores(self, output: SCIMOutput) -> torch.Tensor:
        return output.interaction_logits[:, 1] - output.interaction_logits[:, 0]

    def alignment_scores(self, output: SCIMOutput) -> torch.Tensor:
        token_scores = torch.einsum(
            "bqd,bd->bq",
            output.alignment_probe_embeddings,
            output.alignment_ligand_embedding,
        )
        temperature = max(
            self.config.objective.alignment_pool_temperature, 1e-6
        )
        pooled = torch.logsumexp(token_scores / temperature, dim=1) * temperature
        return self.alignment_scale_log.exp() * pooled + self.alignment_bias
