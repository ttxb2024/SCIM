from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from scim.checkpoint import load_checkpoint
from scim.feature_store import ShardedLigandFeatureStore, TokenFeatureStore
from scim.metrics import targetwise_metrics
from scim.screening import evaluate_screening_frame


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SCIM virtual screening")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--test-csv", type=Path, required=True)
    parser.add_argument("--test-ligand-feature-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shard-ordered", action="store_true",
                        help="Read features in physical shard order; restore source order before metrics")
    args = parser.parse_args()

    device = torch.device(args.device)
    model, _ = load_checkpoint(args.checkpoint)
    model = model.to(device).eval()
    store = TokenFeatureStore(args.feature_dir)
    test_store = (
        ShardedLigandFeatureStore(args.test_ligand_feature_dir, memory_map=True, max_cached_shards=4)
        if args.test_ligand_feature_dir
        else None
    )
    frame = pd.read_csv(args.test_csv)
    aggregate, predictions = evaluate_screening_frame(model, frame, store, device,
        test_store=test_store, batch_size=args.batch_size, shard_ordered=args.shard_ordered)
    _, rows = targetwise_metrics(predictions.label.astype(int).tolist(), predictions.interaction_score.tolist(),
                                predictions.target_id.astype(str).tolist(), predictions.ligand_id.astype(str).tolist())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output_dir / "targets.csv", index=False)
    predictions.to_csv(args.output_dir / "predictions.csv", index=False)
    report: dict[str, Any] = {"rows": len(frame), "interaction": aggregate}
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
