from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from transformers.models.blip_2.configuration_blip_2 import Blip2QFormerConfig
from transformers.models.blip_2.modeling_blip_2 import Blip2QFormerModel

from ..config import SCIMModelConfig
from .coupled_attention import CoupledAttention, SparseResidueAccess
from .layers import masked_mean


@dataclass
class SCIMBackboneOutput:
    probe_states: torch.Tensor
    contextualized_ligand_tokens: torch.Tensor | None = None
    access_state: dict[str, torch.Tensor] | None = None
    cross_attentions: tuple[torch.Tensor, ...] | None = None


class SCIMBackbone(nn.Module):
    """Parameter-sharing interaction and alignment pathways."""

    def __init__(self, config: SCIMModelConfig) -> None:
        super().__init__()
        self.config = config
        qconfig = Blip2QFormerConfig(
            hidden_size=config.hidden_dim,
            encoder_hidden_size=config.protein_feature_dim,
            num_hidden_layers=config.num_blocks,
            num_attention_heads=config.num_attention_heads,
            intermediate_size=config.ffn_dim,
            cross_attention_frequency=config.protein_update_frequency,
            hidden_dropout_prob=config.dropout,
            attention_probs_dropout_prob=config.dropout,
        )
        qconfig.query_length = config.num_probe_tokens
        self.transformer = Blip2QFormerModel(qconfig)
        self.probe_tokens = nn.Parameter(
            torch.empty(1, config.num_probe_tokens, config.hidden_dim)
        )
        nn.init.normal_(self.probe_tokens, mean=0.0, std=qconfig.initializer_range)
        for layer in self.transformer.encoder.layer:
            if not hasattr(layer, "intermediate"):
                layer.intermediate = layer.intermediate_query
            if not hasattr(layer, "output"):
                layer.output = layer.output_query

        self.sparse_residue_access = SparseResidueAccess(
            config.residue_access.budget
        )
        self.global_summary_down = nn.Linear(
            config.protein_feature_dim,
            config.global_protein_summary_dim,
            bias=False,
        )
        self.global_summary_norm = nn.LayerNorm(config.global_protein_summary_dim)
        self.global_summary_up = nn.Linear(
            config.global_protein_summary_dim,
            config.hidden_dim,
            bias=False,
        )

        modules = []
        for block_slot, layer in enumerate(
            layer
            for layer in self.transformer.encoder.layer
            if getattr(layer, "has_cross_attention", False)
        ):
            attention = CoupledAttention.upgrade(
                layer.crossattention.attention,
                block_slot,
                config.coupled_attention.message_code_dim,
            )
            attention.access_callback = self._access_for_block
            modules.append(attention)
        self._coupled_attention_modules = tuple(modules)
        self._residue_mask: torch.Tensor | None = None
        self._access_state: dict[str, torch.Tensor] | None = None
        self._protein_update_calls: list[int] = []

    def _initial_probe_states(
        self,
        protein_residues: torch.Tensor,
        residue_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pooled = masked_mean(protein_residues, residue_mask)
        global_summary = torch.tanh(
            self.global_summary_norm(self.global_summary_down(pooled))
        )
        probes = self.probe_tokens.expand(protein_residues.shape[0], -1, -1)
        probes = probes + self.global_summary_up(global_summary)[:, None, :]
        return probes, global_summary

    def _access_for_block(
        self,
        block_slot: int,
        attention_scores: torch.Tensor,
    ) -> torch.Tensor:
        if self._residue_mask is None:
            raise RuntimeError("protein residue mask is unavailable")
        self._protein_update_calls.append(block_slot)
        if self._access_state is None or not self.config.residue_access.reuse_positions:
            self._access_state = self.sparse_residue_access(
                attention_scores, self._residue_mask
            )
        return self._access_state["mask"]

    @contextmanager
    def _protein_channel(self, residue_mask: torch.Tensor):
        self._residue_mask = residue_mask
        self._access_state = None
        self._protein_update_calls = []
        for module in self._coupled_attention_modules:
            module.scim_active = True
            module.last_message_code_norm = None
            module.last_selected_key_norm = None
        try:
            yield
        finally:
            for module in self._coupled_attention_modules:
                module.scim_active = False

    def _finalize_access_state(
        self,
        protein_residues: torch.Tensor,
        global_summary: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        state: dict[str, Any] = dict(self._access_state or {})
        state["protein_update_blocks"] = torch.tensor(
            self._protein_update_calls, device=protein_residues.device
        )
        state["global_summary_norm"] = global_summary.float().norm(dim=-1).mean()
        message_norms = [
            module.last_message_code_norm
            for module in self._coupled_attention_modules
            if module.last_message_code_norm is not None
        ]
        key_norms = [
            module.last_selected_key_norm
            for module in self._coupled_attention_modules
            if module.last_selected_key_norm is not None
        ]
        zero = protein_residues.new_zeros(())
        state["message_code_norm"] = (
            torch.stack(message_norms).mean() if message_norms else zero
        )
        state["selected_key_norm"] = (
            torch.stack(key_norms).mean() if key_norms else zero
        )
        self._residue_mask = None
        self._access_state = None
        return state

    def forward_alignment_pathway(
        self,
        protein_residues: torch.Tensor,
        residue_mask: torch.Tensor,
        *,
        output_attentions: bool = False,
    ) -> SCIMBackboneOutput:
        probes, global_summary = self._initial_probe_states(
            protein_residues, residue_mask
        )
        probe_mask = residue_mask.new_ones(probes.shape[:2])
        with self._protein_channel(residue_mask):
            output = self.transformer(
                query_embeds=probes,
                attention_mask=probe_mask,
                encoder_hidden_states=protein_residues,
                encoder_attention_mask=residue_mask,
                use_cache=False,
                output_attentions=output_attentions,
                return_dict=True,
            )
        state = self._finalize_access_state(protein_residues, global_summary)
        return SCIMBackboneOutput(
            probe_states=output.last_hidden_state,
            access_state=state,
            cross_attentions=output.cross_attentions,
        )

    def forward_interaction_pathway(
        self,
        protein_residues: torch.Tensor,
        residue_mask: torch.Tensor,
        ligand_tokens: torch.Tensor,
        ligand_mask: torch.Tensor,
        *,
        output_attentions: bool = False,
    ) -> SCIMBackboneOutput:
        probes, global_summary = self._initial_probe_states(
            protein_residues, residue_mask
        )
        probe_mask = residue_mask.new_ones(probes.shape[:2])
        joint = torch.cat((probes, ligand_tokens), dim=1)
        joint_mask = torch.cat((probe_mask, ligand_mask), dim=1)
        embeddings = self.transformer.dropout(self.transformer.layernorm(joint))
        extended_mask = self.transformer.get_extended_attention_mask(
            joint_mask, embeddings.shape[:-1], embeddings.device
        )
        encoder_mask = self.transformer.invert_attention_mask(residue_mask)
        with self._protein_channel(residue_mask):
            output = self.transformer.encoder(
                embeddings,
                attention_mask=extended_mask,
                head_mask=self.transformer.get_head_mask(
                    None, self.transformer.config.num_hidden_layers
                ),
                encoder_hidden_states=protein_residues,
                encoder_attention_mask=encoder_mask,
                past_key_values=None,
                use_cache=False,
                output_attentions=output_attentions,
                output_hidden_states=False,
                return_dict=True,
                query_length=self.config.num_probe_tokens,
            )
        state = self._finalize_access_state(protein_residues, global_summary)
        q = self.config.num_probe_tokens
        return SCIMBackboneOutput(
            probe_states=output.last_hidden_state[:, :q],
            contextualized_ligand_tokens=output.last_hidden_state[:, q:],
            access_state=state,
            cross_attentions=output.cross_attentions,
        )
