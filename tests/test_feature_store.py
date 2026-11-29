import csv

import torch

from scim.feature_store import ShardedLigandFeatureStore, TokenFeatureStore


def test_sharded_ligand_store_reads_indexed_rows(tmp_path):
    root = tmp_path / "test_cache"
    shards = root / "shards"
    shards.mkdir(parents=True)
    smiles = ["CCO", "CCN"]
    keys = [TokenFeatureStore.key(value) for value in smiles]
    tensors = [torch.randn(3, 4).half(), torch.randn(5, 4).half()]
    masks = [torch.tensor([0, 1, 0], dtype=torch.uint8), torch.tensor([0, 1, 1, 1, 0], dtype=torch.uint8)]
    torch.save(
        {"keys": keys, "token_embeddings": tensors, "masks": masks},
        shards / "shard_000000.pt",
    )
    with (root / "ligand_test_tokens_index.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["ligand_key", "shard", "row_in_shard"])
        writer.writeheader()
        for row, key in enumerate(keys):
            writer.writerow({"ligand_key": key, "shard": 0, "row_in_shard": row})
    (root / "COMPLETED").write_text("ok\n")

    store = ShardedLigandFeatureStore(root, max_cached_shards=1)
    for row, value in enumerate(smiles):
        tokens, mask = store.ligand_tokens(value)
        assert torch.equal(tokens, tensors[row])
        assert torch.equal(mask, masks[row].long())
    mapped = ShardedLigandFeatureStore(root, memory_map=True)
    for row, value in enumerate(smiles):
        tokens, mask = mapped.ligand_tokens(value)
        assert torch.equal(tokens, tensors[row])
        assert torch.equal(mask, masks[row].long())
