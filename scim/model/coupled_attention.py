from __future__ import annotations

import math
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.blip_2.modeling_blip_2 import Blip2QFormerMultiHeadAttention


class SparseResidueAccess(nn.Module):
    """Choose exactly ceil(budget * valid_residues) positions per protein."""

    def __init__(self, budget: float) -> None:
        super().__init__()
        if not 0.0 < budget <= 1.0:
            raise ValueError("budget must be in (0, 1]")
        self.budget = float(budget)

    def forward(
        self,
        attention_scores: torch.Tensor,
        residue_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        valid = residue_mask.to(device=attention_scores.device, dtype=torch.bool)
        access_scores = torch.logsumexp(attention_scores.float(), dim=(1, 2))
        access_scores = access_scores.masked_fill(~valid, -torch.inf)
        valid_count = valid.sum(-1)
        if bool((valid_count == 0).any()):
            raise ValueError("SCIM requires at least one valid protein residue")
        keep_count = torch.ceil(valid_count.float() * self.budget).long().clamp_min(1)

        order = access_scores.argsort(dim=-1, descending=True)
        ranks = torch.empty_like(order)
        positions = torch.arange(order.shape[-1], device=order.device)[None, :]
        ranks.scatter_(1, order, positions.expand_as(order))
        selected = (ranks < keep_count[:, None]) & valid
        active_ratio = selected.sum(-1).float() / valid_count.float()
        return {
            "mask": selected.to(attention_scores.dtype),
            "selected_positions": selected,
            "access_scores": access_scores,
            "active_ratio": active_ratio.mean(),
            "active_ratio_per_sample": active_ratio,
            "active_count_per_sample": selected.sum(-1),
        }


class CoupledAttention(Blip2QFormerMultiHeadAttention):
    """Protein cross-attention that transmits a compressed relation message.

    Standard attention weights determine where a probe reads. The transmitted
    message is the multiplicative relation between the probe query and the
    attention-pooled protein key, compressed through a low-dimensional code.
    """

    @classmethod
    def upgrade(
        cls,
        module: Blip2QFormerMultiHeadAttention,
        block_slot: int,
        message_code_dim: int,
    ) -> "CoupledAttention":
        module.__class__ = cls
        module.scim_active = False
        module.block_slot = block_slot
        module.access_callback = None
        module.message_down = nn.Linear(
            module.all_head_size, message_code_dim, bias=False
        )
        module.message_norm = nn.LayerNorm(message_code_dim)
        module.message_up = nn.Linear(
            message_code_dim, module.all_head_size, bias=False
        )
        module.last_message_code_norm = None
        module.last_selected_key_norm = None
        return module

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        head_mask: torch.Tensor | None = None,
        encoder_hidden_states: torch.Tensor | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        output_attentions: bool = False,
    ) -> tuple[Any, ...]:
        callback: Callable[[int, torch.Tensor], torch.Tensor] | None = (
            self.access_callback
        )
        if not self.scim_active or callback is None or encoder_hidden_states is None:
            return super().forward(
                hidden_states,
                attention_mask,
                head_mask,
                encoder_hidden_states,
                encoder_attention_mask,
                past_key_value,
                output_attentions,
            )

        key = self.transpose_for_scores(self.key(encoder_hidden_states))
        query = self.transpose_for_scores(self.query(hidden_states))
        scores = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(
            self.attention_head_size
        )
        selected = callback(self.block_slot, scores).to(dtype=torch.bool)
        if encoder_attention_mask is not None:
            scores = scores + encoder_attention_mask
        scores = scores.masked_fill(
            ~selected[:, None, None, :], torch.finfo(scores.dtype).min
        )
        probabilities = F.softmax(scores, dim=-1)
        if self.save_attention:
            self.save_attention_map(probabilities)
            probabilities.register_hook(self.save_attn_gradients)

        weights = self.dropout(probabilities)
        if head_mask is not None:
            weights = weights * head_mask

        selected_key = torch.matmul(weights, key)
        relation = query * selected_key
        relation = relation.permute(0, 2, 1, 3).contiguous()
        relation = relation.view(*relation.shape[:-2], self.all_head_size)
        message_code = self.message_norm(self.message_down(relation))
        context = self.message_up(F.gelu(message_code))
        self.last_message_code_norm = message_code.float().norm(dim=-1).mean()
        self.last_selected_key_norm = selected_key.float().norm(dim=-1).mean()

        outputs = (context, probabilities) if output_attentions else (context,)
        return outputs + ((key, key),)
