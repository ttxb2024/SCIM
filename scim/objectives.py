from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F

from .config import ObjectiveConfig
from .model.scim import SCIM, SCIMOutput


@dataclass
class LossOutput:
    total: torch.Tensor
    interaction: torch.Tensor
    alignment: torch.Tensor
    ranking: torch.Tensor


def build_alignment_valid_mask(
    protein_keys: Sequence[str],
    ligand_keys: Sequence[str],
    protein_sequences: Sequence[str],
    ligand_smiles: Sequence[str],
    sequence_to_positive_smiles: dict[str, set[str] | list[str]] | None,
    device: torch.device,
) -> torch.Tensor:
    """Exclude duplicate entities and known positives from alignment negatives."""
    size = len(protein_keys)
    valid = torch.ones((size, size), device=device, dtype=torch.bool)
    positives = sequence_to_positive_smiles or {}
    for row in range(size):
        known = positives.get(protein_sequences[row], ())
        for column in range(size):
            if row == column:
                continue
            if (
                protein_keys[row] == protein_keys[column]
                or ligand_keys[row] == ligand_keys[column]
                or ligand_smiles[column] in known
            ):
                valid[row, column] = False
    return valid


def alignment_loss(
    model: SCIM,
    output: SCIMOutput,
    labels: torch.Tensor,
    valid_pair_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    per_probe = torch.einsum(
        "bqd,kd->bqk",
        output.alignment_probe_embeddings,
        output.alignment_ligand_embedding,
    )
    temperature = max(model.config.objective.alignment_pool_temperature, 1e-6)
    raw_scores = torch.logsumexp(per_probe / temperature, dim=1) * temperature
    scores = model.alignment_scale_log.exp() * raw_scores + model.alignment_bias
    diagonal = torch.arange(labels.numel(), device=labels.device)
    valid = (
        torch.ones_like(scores, dtype=torch.bool)
        if valid_pair_mask is None
        else valid_pair_mask.bool()
    )
    valid[diagonal, diagonal] = True
    targets = torch.zeros_like(scores)
    targets[diagonal, diagonal] = labels.float()
    matrix = F.binary_cross_entropy_with_logits(
        scores.float(), targets.float(), reduction="none"
    )
    normalization = model.config.objective.alignment_normalization
    if normalization == "legacy_batch":
        denominator = float(labels.numel())
    elif normalization == "valid_pairs":
        denominator = valid.sum().clamp_min(1).to(matrix.dtype)
    else:
        raise ValueError(f"unknown alignment normalization: {normalization}")
    return (matrix * valid).sum() / denominator


def pairwise_ranking_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    group_ids: Sequence[str] | None,
    margin: float,
    *,
    sort_groups: bool = False,
) -> torch.Tensor:
    if group_ids is None or len(group_ids) != labels.numel():
        return scores.new_zeros(())
    losses = []
    groups = sorted(set(map(str, group_ids))) if sort_groups else dict.fromkeys(map(str, group_ids))
    for group_id in groups:
        indices = torch.tensor(
            [i for i, value in enumerate(group_ids) if str(value) == group_id],
            device=scores.device,
        )
        group_scores, group_labels = scores[indices], labels[indices]
        positive = group_scores[group_labels > 0]
        negative = group_scores[group_labels <= 0]
        if positive.numel() and negative.numel():
            losses.append(
                F.softplus(margin - positive[:, None] + negative[None, :]).mean()
            )
    return torch.stack(losses).mean() if losses else scores.new_zeros(())


def listwise_ranking_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    group_ids: Sequence[str] | None,
    temperature: float,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    if group_ids is None or len(group_ids) != labels.numel():
        return scores.new_zeros(())
    losses = []
    tau = max(float(temperature), 1e-6)
    for group_id in dict.fromkeys(map(str, group_ids)):
        indices = torch.tensor(
            [i for i, value in enumerate(group_ids) if str(value) == group_id],
            device=scores.device,
        )
        group_labels = labels[indices]
        positive = torch.nonzero(group_labels > 0, as_tuple=False).flatten()
        negative = torch.nonzero(group_labels <= 0, as_tuple=False).flatten()
        if positive.numel() != 1 or not negative.numel():
            continue
        log_probabilities = F.log_softmax(scores[indices].float() / tau, dim=0)
        if label_smoothing == 0.0:
            losses.append(-log_probabilities[positive[0]])
        else:
            target = torch.full_like(
                log_probabilities, label_smoothing / float(negative.numel())
            )
            target[positive[0]] = 1.0 - label_smoothing
            losses.append(-(target * log_probabilities).sum())
    return torch.stack(losses).mean() if losses else scores.new_zeros(())


def compute_loss(
    model: SCIM,
    output: SCIMOutput,
    labels: torch.Tensor,
    *,
    sample_weights: torch.Tensor | None = None,
    protein_ids: Sequence[str] | None = None,
    ranking_group_ids: Sequence[str] | None = None,
    valid_pair_mask: torch.Tensor | None = None,
    weights: ObjectiveConfig | None = None,
) -> LossOutput:
    cfg = weights or model.config.objective
    interaction_rows = F.cross_entropy(
        output.interaction_logits.float(), labels.long(), reduction="none",
        label_smoothing=cfg.classification_label_smoothing,
    )
    groups = ranking_group_ids if ranking_group_ids is not None else protein_ids
    if cfg.classification_reduction == "group_mean":
        if groups is None or len(groups) != labels.numel():
            raise ValueError("group-mean classification requires complete anchor IDs")
        group_rows: dict[str, list[int]] = {}
        for index, group in enumerate(groups):
            group_rows.setdefault(str(group), []).append(index)
        interaction = torch.stack([
            interaction_rows[indices].mean() for indices in group_rows.values()
        ]).mean()
    elif cfg.classification_reduction != "sample_mean":
        raise ValueError("unsupported classification reduction")
    elif sample_weights is None:
        interaction = interaction_rows.mean()
    else:
        normalized = sample_weights.float().clamp_min(0)
        interaction = (interaction_rows * normalized).sum() / normalized.sum().clamp_min(
            1e-8
        )
    alignment = alignment_loss(model, output, labels, valid_pair_mask)
    logits = output.interaction_logits.float()
    scores = logits[:, 1] - logits[:, 0]
    if cfg.ranking_mode == "listwise":
        ranking = listwise_ranking_loss(
            scores,
            labels,
            groups,
            cfg.ranking_temperature,
            cfg.ranking_label_smoothing,
        )
    elif cfg.ranking_mode == "pairwise":
        ranking = pairwise_ranking_loss(scores, labels, groups, cfg.ranking_margin)
    else:
        raise ValueError(f"unknown ranking mode: {cfg.ranking_mode}")
    total = (
        cfg.interaction_weight * interaction
        + cfg.alignment_weight * alignment
        + cfg.ranking_weight * ranking
    )
    return LossOutput(total, interaction, alignment, ranking)
