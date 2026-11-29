from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from scim.metrics import targetwise_metrics, tie_averaged_bedroc


def main():
    parser = argparse.ArgumentParser(description="Recompute screening metrics from published raw scores")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--test-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    frame = pd.read_csv(args.predictions).sort_values("source_row")
    if frame.source_row.tolist() != list(range(len(frame))):
        raise ValueError("Prediction rows must cover every source row once")
    source = pd.read_csv(args.test_csv, usecols=["pair_id", "target_id", "label", "ligand_id"])
    for key in source.columns:
        if frame[key].astype(str).tolist() != source[key].astype(str).tolist():
            raise ValueError(f"Original test-row identity mismatch: {key}")
    aggregate, rows = targetwise_metrics(frame.label.astype(int).tolist(),
        frame.interaction_score.tolist(), frame.target_id.astype(str).tolist(), frame.ligand_id.astype(str).tolist())
    neutral = []
    for _, part in frame.groupby("target_id", sort=True):
        part = part.loc[part.groupby("ligand_id", sort=False).interaction_score.idxmax()]
        if part.label.nunique() == 2:
            neutral.append(tie_averaged_bedroc(part.label.to_numpy(int), part.interaction_score.to_numpy(float)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output_dir / "targets.csv", index=False)
    report = {"rows": len(frame), "interaction": aggregate,
              "mean_tie_averaged_bedroc": sum(neutral)/len(neutral)}
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
