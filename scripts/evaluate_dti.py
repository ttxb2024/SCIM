from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from scim.checkpoint import load_checkpoint
from scim.datasets import FeatureCollator, PairDataset
from scim.feature_store import CompositeTokenFeatureStore, TokenFeatureStore
from scim.metrics import classification_metrics, select_classification_threshold
from scim.evaluation import evaluate


def _resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate one SCIM DTI checkpoint with a validation-selected threshold"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    config_path = args.config.resolve()
    root = next(
        parent
        for parent in (config_path.parent, *config_path.parents)
        if (parent / "pyproject.toml").exists()
    )
    run = yaml.safe_load(config_path.read_text())
    paths = run["paths"]
    feature_dirs = [_resolve(root, item) for item in paths["feature_dirs"]]
    store: TokenFeatureStore | CompositeTokenFeatureStore
    store = (
        TokenFeatureStore(feature_dirs[0])
        if len(feature_dirs) == 1
        else CompositeTokenFeatureStore(feature_dirs)
    )
    model, _ = load_checkpoint(args.checkpoint)
    device = torch.device(args.device)
    model = model.to(device).eval()
    collator = FeatureCollator(store)

    def loader(name: str) -> DataLoader:
        dataset = PairDataset(_resolve(root, paths[name]), store)
        return DataLoader(
            dataset,
            batch_size=int(run["evaluation"].get("batch_size", 64)),
            shuffle=False,
            num_workers=int(run["evaluation"].get(
                "num_workers", run.get("runtime", {}).get("num_workers", 4))),
            pin_memory=device.type == "cuda",
            collate_fn=collator,
        )

    _, valid_predictions = evaluate(
        model, loader("valid_csv"), device, virtual_screening=False
    )
    _, test_predictions = evaluate(
        model, loader("test_csv"), device, virtual_screening=False
    )
    valid_predictions = valid_predictions.drop_duplicates("pair_id")
    test_predictions = test_predictions.drop_duplicates("pair_id")
    threshold, validation_report = select_classification_threshold(
        valid_predictions["label"], valid_predictions["interaction_score"]
    )
    test_report = classification_metrics(
        test_predictions["label"], test_predictions["interaction_score"], threshold
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    valid_predictions.to_csv(args.output_dir / "validation_predictions.csv", index=False)
    test_predictions.to_csv(args.output_dir / "test_predictions.csv", index=False)
    report = {
        "selection_split": "validation",
        "scoring_head": "interaction",
        "validation": validation_report,
        "test": test_report,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
