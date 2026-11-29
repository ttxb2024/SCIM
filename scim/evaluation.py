from __future__ import annotations
from typing import Any
import pandas as pd
import torch
from torch.utils.data import DataLoader
from .model.scim import SCIM, SCIMOutput
from .metrics import binary_metrics, targetwise_metrics


def _move(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def paired_scores(model: SCIM, output: SCIMOutput) -> dict[str, torch.Tensor]:
    return {
        "interaction": model.interaction_scores(output),
        "alignment": model.alignment_scores(output),
    }


@torch.no_grad()
def evaluate(
    model: SCIM,
    loader: DataLoader,
    device: torch.device,
    *,
    virtual_screening: bool,
) -> tuple[dict[str, Any], pd.DataFrame]:
    model.eval()
    labels: list[int] = []
    target_ids: list[str] = []
    ligand_ids: list[str] = []
    pair_ids: list[str] = []
    scores: dict[str, list[float]] = {"interaction": [], "alignment": []}
    access_total = 0.0
    sample_count = 0
    for batch in loader:
        batch = _move(batch, device)
        with torch.amp.autocast(
            device.type, dtype=torch.float16, enabled=device.type == "cuda"
        ):
            output = model(
                batch["protein_features"],
                batch["protein_mask"],
                batch["ligand_features"],
                batch["ligand_mask"],
            )
        batch_scores = paired_scores(model, output)
        labels.extend(batch["labels"].cpu().tolist())
        target_ids.extend(batch["target_ids"])
        ligand_ids.extend(batch["ligand_ids"])
        pair_ids.extend(batch["pair_ids"])
        for head in scores:
            scores[head].extend(batch_scores[head].float().cpu().tolist())
        batch_size = int(batch["labels"].numel())
        access_total += float(output.access_state["active_ratio"].cpu()) * batch_size
        sample_count += batch_size

    predictions = pd.DataFrame(
        {
            "pair_id": pair_ids,
            "target_id": target_ids,
            "ligand_id": ligand_ids,
            "label": labels,
            "interaction_score": scores["interaction"],
            "alignment_score": scores["alignment"],
        }
    )
    metrics: dict[str, Any] = {
        "residue_access_ratio": access_total / max(sample_count, 1)
    }
    for head, values in scores.items():
        if virtual_screening:
            aggregate, _ = targetwise_metrics(labels, values, target_ids, ligand_ids)
            metrics[head] = aggregate
        else:
            seen: set[str] = set()
            unique_labels: list[int] = []
            unique_scores: list[float] = []
            for pair_id, label, score in zip(pair_ids, labels, values, strict=True):
                if pair_id in seen:
                    continue
                seen.add(pair_id)
                unique_labels.append(label)
                unique_scores.append(score)
            metrics[head] = binary_metrics(unique_labels, unique_scores)
    return metrics, predictions
