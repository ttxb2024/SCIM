from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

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


class VariableAnchorGroupBatchSampler(Sampler[list[int]]):
    """Pack complete positive/negative anchor groups into variable-size batches."""

    def __init__(
        self,
        dataset: PairDataset,
        *,
        batch_size: int,
        seed: int,
        drop_last: bool = False,
    ) -> None:
        if batch_size <= 1:
            raise ValueError("batch_size must be greater than one")
        groups: dict[str, list[int]] = {}
        for index, row in enumerate(dataset.records):
            anchor = row.get("anchor_pair_id")
            if anchor is None or pd.isna(anchor) or not str(anchor).strip():
                raise ValueError("Grouped training requires a non-empty anchor_pair_id")
            groups.setdefault(str(anchor), []).append(index)
        invalid = []
        for anchor, indices in groups.items():
            labels = [int(float(dataset.records[index]["label"])) for index in indices]
            if sum(labels) != 1 or len(indices) < 2 or len(indices) > batch_size:
                invalid.append((anchor, len(indices), sum(labels)))
        if invalid:
            raise ValueError(f"Invalid variable anchor groups: {invalid[:5]}")
        self.groups = list(groups.values())
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _batches(self) -> list[list[int]]:
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(len(self.groups), generator=generator).tolist()
        batches: list[list[int]] = []
        current: list[int] = []
        for group_index in order:
            group = self.groups[group_index]
            if current and len(current) + len(group) > self.batch_size:
                batches.append(current)
                current = []
            current.extend(group)
        if current and not self.drop_last:
            batches.append(current)
        return batches

    def __iter__(self):
        yield from self._batches()

    def __len__(self) -> int:
        return len(self._batches())


class FeatureCollator:
    def __init__(self, store: TokenFeatureStore) -> None:
        self.store = store

    @staticmethod
    def _pad(items: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
        if not items:
            raise ValueError("Cannot collate an empty batch.")
        target_length = max(int(tokens.shape[0]) for tokens, _ in items)
        feature_dim = int(items[0][0].shape[1])
        values = np.zeros((len(items), target_length, feature_dim), dtype=np.float32)
        masks = np.zeros((len(items), target_length), dtype=np.int64)
        for index, (tokens, mask) in enumerate(items):
            length = min(int(tokens.shape[0]), target_length)
            values[index, :length] = tokens[:length].float().numpy()
            masks[index, :length] = mask[:length].long().numpy()
        return torch.from_numpy(values), torch.from_numpy(masks)

    @staticmethod
    def _text(row: dict[str, Any], *keys: str) -> str:
        for key in keys:
            value = row.get(key)
            if value is not None and not pd.isna(value) and str(value).strip():
                return str(value)
        return ""

    def __call__(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        proteins = [
            self.store.protein_tokens_by_row(int(row["_protein_feature_row"]))
            if "_protein_feature_row" in row
            else self.store.protein_tokens(str(row["protein_sequence"]))
            for row in records
        ]
        ligands = [
            self.store.ligand_tokens_by_row(int(row["_ligand_feature_row"]))
            if "_ligand_feature_row" in row
            else self.store.ligand_tokens(str(row["ligand_smiles"]))
            for row in records
        ]
        protein_features, protein_mask = self._pad(proteins)
        ligand_features, ligand_mask = self._pad(ligands)
        pair_ids = [str(row.get("pair_id", index)) for index, row in enumerate(records)]
        batch = {
            "protein_features": protein_features,
            "protein_mask": protein_mask,
            "ligand_features": ligand_features,
            "ligand_mask": ligand_mask,
            "labels": torch.tensor([int(float(row["label"])) for row in records]),
            "sample_weights": torch.tensor(
                [float(row.get("sample_weight", 1.0)) for row in records],
                dtype=torch.float32,
            ),
            "protein_ids": [str(row.get("protein_id", row["protein_sequence"])) for row in records],
            "anchor_ids": [
                self._text(row, "anchor_pair_id", "pair_id") for row in records
            ],
            "ligand_ids": [str(row.get("ligand_id", row["ligand_smiles"])) for row in records],
            "protein_duplicate_keys": [
                self._text(row, "protein_duplicate_key", "pocket_pdb_id", "protein_id")
                for row in records
            ],
            "ligand_duplicate_keys": [
                self._text(row, "ligand_duplicate_key", "ligand_smiles", "ligand_id")
                for row in records
            ],
            "protein_sequences": [str(row["protein_sequence"]) for row in records],
            "ligand_smiles": [str(row["ligand_smiles"]) for row in records],
            "target_ids": [str(row.get("target_id", row.get("protein_id", ""))) for row in records],
            "pair_ids": pair_ids,
        }
        return batch


def load_positive_index(path: str | Path | None) -> dict[str, list[str]]:
    if path is None:
        return {}
    payload = json.loads(Path(path).read_text())
    return payload.get("seq_to_positive_smiles", payload)
