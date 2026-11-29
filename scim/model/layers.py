from __future__ import annotations

import torch
import torch.nn as nn


def masked_mean(tokens: torch.Tensor, mask: torch.Tensor, start_index: int = 0) -> torch.Tensor:
    tokens = tokens[:, start_index:]
    mask = mask[:, start_index:].to(device=tokens.device, dtype=tokens.dtype)
    return (tokens * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1.0)


class Projection(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.proj = nn.Linear(input_dim, output_dim)
        self.norm = nn.LayerNorm(output_dim)
        self.dropout_layer = nn.Dropout(dropout)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.dropout_layer(self.norm(self.proj(value)))


class InteractionPredictionHead(nn.Module):
    def __init__(self, hidden_size: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 2),
        )

    def forward(self, tokens: torch.Tensor, temperature: float | None = None) -> torch.Tensor:
        per_token = self.classifier(tokens)
        if temperature is None:
            return per_token.mean(dim=1)
        return torch.logsumexp(per_token.float() / temperature, dim=1) * temperature
