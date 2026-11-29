from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from .datasets import FeatureCollator
from .feature_store import ShardedLigandFeatureStore, TokenFeatureStore
from .metrics import targetwise_metrics


@torch.no_grad()
def evaluate_screening_frame(model, frame: pd.DataFrame, store: TokenFeatureStore,
                             device: torch.device, *, test_store: ShardedLigandFeatureStore | None = None,
                             batch_size: int = 128, shard_ordered: bool = False):
    """Read frozen features efficiently; always restore source order for ranking ties."""
    model.eval()
    frame = frame.copy()
    frame["source_row"] = np.arange(len(frame))
    if shard_ordered and test_store is not None:
        def location(smiles):
            key = store.key(smiles)
            return (-1, store.ligand_index[key]) if key in store.ligand_index else test_store.index[key]
        frame["_location"] = frame.ligand_smiles.map(location)
        frame = frame.sort_values("_location", kind="stable")
    rows = []
    for start in range(0, len(frame), batch_size):
        batch = frame.iloc[start:start+batch_size]
        proteins = [store.protein_tokens(str(value)) for value in batch.protein_sequence]
        ligands = []
        for smiles in batch.ligand_smiles.astype(str):
            if store.contains("ligand", smiles):
                ligands.append(store.ligand_tokens(smiles))
            elif test_store is not None:
                ligands.append(test_store.ligand_tokens(smiles))
            else:
                raise KeyError("Missing ligand feature")
        protein, protein_mask = [x.to(device) for x in FeatureCollator._pad(proteins)]
        ligand, ligand_mask = [x.to(device) for x in FeatureCollator._pad(ligands)]
        with torch.amp.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            intermediate = model.ligand_input_projection(ligand)
            ligand_tokens = model.ligand_interaction_projection(intermediate)
            interaction = model.scim_backbone.forward_interaction_pathway(
                protein, protein_mask, ligand_tokens, ligand_mask)
            logits = model.interaction_head(interaction.probe_states,
                                           model.config.objective.interaction_pool_temperature)
            scores = logits[:, 1] - logits[:, 0]
            if start == 0:
                n = min(len(batch), 8)
                native = model(protein[:n], protein_mask[:n], ligand[:n], ligand_mask[:n])
                expected = model.interaction_scores(native)
                tolerance = 0.03 if device.type == "cuda" else 1e-5
                if not torch.allclose(scores[:n].float(), expected.float(), atol=tolerance, rtol=0):
                    raise RuntimeError("Fast screening score differs from native forward")
        selected = batch[["source_row", "pair_id", "target_id", "ligand_id", "label"]].copy()
        selected["interaction_score"] = scores.float().cpu().tolist()
        rows.append(selected)
    predictions = pd.concat(rows, ignore_index=True).sort_values("source_row")
    if predictions.source_row.tolist() != list(range(len(frame))):
        raise RuntimeError("Screening row coverage mismatch")
    metrics, _ = targetwise_metrics(predictions.label.astype(int).tolist(),
        predictions.interaction_score.tolist(), predictions.target_id.astype(str).tolist(),
        predictions.ligand_id.astype(str).tolist())
    return metrics, predictions
