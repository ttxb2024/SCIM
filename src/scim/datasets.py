from __future__ import annotations
from pathlib import Path
from typing import Any, Sequence
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from .feature_store import TokenFeatureStore


class PairDataset(Dataset[dict[str, Any]]):
    def __init__(self, csv_path: str | Path, store: TokenFeatureStore | None = None) -> None:
        self.path = Path(csv_path)
        frame = pd.read_csv(self.path)
        required = {"protein_sequence", "ligand_smiles", "label"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{self.path} lacks columns {sorted(missing)}")
        self.records = frame.to_dict("records")
        if store is not None:
            for row in self.records:
                row["_protein_feature_row"] = store.feature_row(
                    "protein", str(row["protein_sequence"])
                )
                row["_ligand_feature_row"] = store.feature_row(
                    "ligand", str(row["ligand_smiles"])
                )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.records[index]


class FeatureCollator:

    def __init__(self, store: TokenFeatureStore) -> None:
        self.store = store

    @staticmethod
    def _pad(items: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
        if not items:
            raise ValueError('Cannot collate an empty batch.')
        target_length = max((int(tokens.shape[0]) for (tokens, _) in items))
        feature_dim = int(items[0][0].shape[1])
        values = np.zeros((len(items), target_length, feature_dim), dtype=np.float32)
        masks = np.zeros((len(items), target_length), dtype=np.int64)
        for (index, (tokens, mask)) in enumerate(items):
            length = min(int(tokens.shape[0]), target_length)
            values[index, :length] = tokens[:length].float().numpy()
            masks[index, :length] = mask[:length].long().numpy()
        return (torch.from_numpy(values), torch.from_numpy(masks))

    def __call__(self, records):
        proteins = [self.store.protein_tokens_by_row(int(row["_protein_feature_row"]))
                    if "_protein_feature_row" in row else self.store.protein_tokens(str(row["protein_sequence"]))
                    for row in records]
        ligands = [self.store.ligand_tokens_by_row(int(row["_ligand_feature_row"]))
                   if "_ligand_feature_row" in row else self.store.ligand_tokens(str(row["ligand_smiles"]))
                   for row in records]
        protein_features, protein_mask = self._pad(proteins)
        ligand_features, ligand_mask = self._pad(ligands)
        return {
            "protein_features": protein_features,
            "protein_mask": protein_mask,
            "ligand_features": ligand_features,
            "ligand_mask": ligand_mask,
            "labels": torch.tensor([int(float(row["label"])) for row in records]),
            "target_ids": [str(row.get("target_id", row.get("protein_id", ""))) for row in records],
            "ligand_ids": [str(row.get("ligand_id", row["ligand_smiles"])) for row in records],
            "pair_ids": [str(row.get("pair_id", index)) for index, row in enumerate(records)],
        }

