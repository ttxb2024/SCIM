from __future__ import annotations

import csv
import hashlib
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch


def _first_existing(root: Path, names: tuple[str, ...]) -> Path:
    for name in names:
        path = root / name
        if path.exists():
            return path
    raise FileNotFoundError(f"None of {names} exists under {root}")


class TokenFeatureStore:
    """In-memory index over frozen variable-length PLM token features."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        protein_path = _first_existing(
            self.root,
            ("protein_scim_tokens.pt",),
        )
        ligand_path = _first_existing(
            self.root,
            ("ligand_scim_tokens.pt",),
        )
        protein_index = _first_existing(
            self.root,
            ("protein_scim_tokens_index.csv",),
        )
        ligand_index = _first_existing(
            self.root,
            ("ligand_scim_tokens_index.csv",),
        )
        self.protein = torch.load(protein_path, map_location="cpu", weights_only=False)
        self.ligand = torch.load(ligand_path, map_location="cpu", weights_only=False)
        self.protein_index = self._read_index(protein_index, "protein_key")
        self.ligand_index = self._read_index(ligand_index, "ligand_key")
        self.protein_dim = int(self.protein["output_dim"])
        self.ligand_dim = int(self.ligand["output_dim"])

    @staticmethod
    def _read_index(path: Path, key: str) -> dict[str, int]:
        with path.open(newline="", encoding="utf-8") as handle:
            return {row[key]: int(row["feature_row"]) for row in csv.DictReader(handle)}

    @staticmethod
    def key(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    @staticmethod
    def _item(payload: dict[str, Any], field: str, index: int) -> torch.Tensor:
        value = payload[field]
        return value[index] if isinstance(value, (list, tuple)) else value[index]

    def _get(self, side: str, text: str, max_length: int) -> tuple[torch.Tensor, torch.Tensor]:
        payload = self.protein if side == "protein" else self.ligand
        index = self.protein_index if side == "protein" else self.ligand_index
        key = self.key(text)
        if key not in index:
            raise KeyError(f"Missing {side} feature for sha1={key}")
        return self._get_row(side, index[key], max_length)

    def _get_row(self, side: str, row: int, max_length: int) -> tuple[torch.Tensor, torch.Tensor]:
        payload = self.protein if side == "protein" else self.ligand
        tokens = self._item(payload, "token_embeddings", row)[:max_length]
        attention = self._item(payload, "attention_masks", row)[:max_length].long()
        special = self._item(payload, "special_tokens_masks", row)[:max_length].long()
        return tokens, attention * (1 - special)

    def protein_tokens(self, sequence: str) -> tuple[torch.Tensor, torch.Tensor]:
        return self._get("protein", sequence, 1024)

    def ligand_tokens(self, smiles: str) -> tuple[torch.Tensor, torch.Tensor]:
        return self._get("ligand", smiles, 256)

    def protein_tokens_by_row(self, row: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self._get_row("protein", row, 1024)

    def ligand_tokens_by_row(self, row: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self._get_row("ligand", row, 256)

    def feature_row(self, side: str, text: str) -> int:
        index = self.protein_index if side == "protein" else self.ligand_index
        key = self.key(text)
        if key not in index:
            raise KeyError(f"Missing {side} feature for sha1={key}")
        return index[key]

    def contains(self, side: str, text: str) -> bool:
        index = self.protein_index if side == "protein" else self.ligand_index
        return self.key(text) in index


class CompositeTokenFeatureStore:
    """Expose multiple immutable feature stores through one row-addressable view."""

    def __init__(self, roots: list[str | Path]) -> None:
        self.stores = [TokenFeatureStore(root) for root in roots]
        if not self.stores:
            raise ValueError("at least one feature store is required")
        self.protein_dim = self.stores[0].protein_dim
        self.ligand_dim = self.stores[0].ligand_dim
        if any(store.protein_dim != self.protein_dim for store in self.stores):
            raise ValueError("protein feature dimensions do not match")
        if any(store.ligand_dim != self.ligand_dim for store in self.stores):
            raise ValueError("ligand feature dimensions do not match")
        self.protein_offsets: list[int] = []
        self.ligand_offsets: list[int] = []
        protein_offset = ligand_offset = 0
        for store in self.stores:
            self.protein_offsets.append(protein_offset)
            self.ligand_offsets.append(ligand_offset)
            protein_offset += len(store.protein_index)
            ligand_offset += len(store.ligand_index)

    def feature_row(self, side: str, text: str) -> int:
        offsets = self.protein_offsets if side == "protein" else self.ligand_offsets
        for store, offset in zip(self.stores, offsets, strict=True):
            if store.contains(side, text):
                return offset + store.feature_row(side, text)
        raise KeyError(f"missing {side} feature")

    def protein_tokens_by_row(self, row: int) -> tuple[torch.Tensor, torch.Tensor]:
        for index in range(len(self.stores) - 1, -1, -1):
            if row >= self.protein_offsets[index]:
                return self.stores[index].protein_tokens_by_row(
                    row - self.protein_offsets[index]
                )
        raise IndexError(row)

    def ligand_tokens_by_row(self, row: int) -> tuple[torch.Tensor, torch.Tensor]:
        for index in range(len(self.stores) - 1, -1, -1):
            if row >= self.ligand_offsets[index]:
                return self.stores[index].ligand_tokens_by_row(
                    row - self.ligand_offsets[index]
                )
        raise IndexError(row)


class ShardedLigandFeatureStore:
    """Lazy, bounded-memory access to a large test-only ligand cache."""

    def __init__(self, root: str | Path, *, max_cached_shards: int = 2, memory_map: bool = False) -> None:
        self.root = Path(root)
        if not (self.root / "COMPLETED").exists():
            raise RuntimeError(f"Incomplete ligand feature cache: {self.root}")
        index_path = self.root / "ligand_test_tokens_index.csv"
        with index_path.open(newline="", encoding="utf-8") as handle:
            self.index = {
                row["ligand_key"]: (int(row["shard"]), int(row["row_in_shard"]))
                for row in csv.DictReader(handle)
            }
        self.max_cached_shards = max(1, int(max_cached_shards))
        self.memory_map = bool(memory_map)
        self._shards: OrderedDict[int, dict[str, Any]] = OrderedDict()

    def contains(self, smiles: str) -> bool:
        return TokenFeatureStore.key(smiles) in self.index

    def _load_shard(self, shard: int) -> dict[str, Any]:
        payload = self._shards.pop(shard, None)
        if payload is None:
            payload = torch.load(
                self.root / "shards" / f"shard_{shard:06d}.pt",
                map_location="cpu",
                weights_only=False,
                mmap=self.memory_map,
            )
        self._shards[shard] = payload
        while len(self._shards) > self.max_cached_shards:
            self._shards.popitem(last=False)
        return payload

    def ligand_tokens(self, smiles: str) -> tuple[torch.Tensor, torch.Tensor]:
        key = TokenFeatureStore.key(smiles)
        if key not in self.index:
            raise KeyError(f"Missing test ligand feature for sha1={key}")
        shard, row = self.index[key]
        payload = self._load_shard(shard)
        return payload["token_embeddings"][row], payload["masks"][row].long()
