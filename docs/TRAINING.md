# Training

Run `scim-train --config <yaml>` after installing the full data and feature assets.
Configurations use project-relative data paths; outputs are written under `runs/`.
BindingDB training and evaluation share `configs/bindingdb/<setting>/foldN.yaml`.
Virtual screening uses `configs/virtual_screening.yaml`.
Frozen ESM-2 and ChemBERTa-2 features are inputs, not trainable encoders.
The model forward and interaction-only inference rule are unchanged.

| Task | LR | Interaction / alignment / ranking weights | Optimizer | Batch x accumulation | Schedule | Epoch ceiling / patience | Seeds |
|---|---:|---|---|---|---|---|---|
| BindingDB Warm | 1.25e-4 | 1 / 1 / 0 | AdamW | 64 x 2 | Cosine, 6% warmup | 100 / 20 | 1, 2, 3 |
| BindingDB Drug-cold | 3e-4 | 1 / 1 / 0.3 | AdamW | 64 x 2 | Linear, 6% warmup | 100 / 20 | 1, 2, 3 |
| BindingDB Protein-cold | 1.25e-4 | 1 / 0 / 1 | AdamW | 64 x 2 | Linear, 6% warmup | 100 / 20 | 1, 2, 3 |
| BindingDB Blind | 7.5e-5 | 1 / 1 / 0.3 | AdamW | 64 x 2 | Linear, 6% warmup | 100 / 20 | 1, 2, 3 |
| Virtual screening | 1.5e-5 | 0.5 / 5 / 1 | SAM-AdamW | 64 x 16 | Cosine, 2-epoch warmup, 12-epoch horizon | 14 / 30 | 2 |

All tasks use Top-10% access, hidden size 256, 10 blocks, eight heads,
32-dimensional messages, dropout 0.1, weight decay 0.05 and gradient clipping 1.
BindingDB uses 16 probes with ESM-2 150M / ChemBERTa-2 77M features; virtual
screening uses 64 probes with ESM-2 650M / ChemBERTa-2 100M features.

Interaction supervision is two-class cross-entropy. Alignment is masked sigmoid
supervision. BindingDB cold-start ranking compares observed positive and negative
pairs within a protein, using softplus margin 0.1. Virtual-screening ranking is
within-anchor listwise supervision, temperature 0.05 and smoothing 0.1;
classification averages complete anchor groups with smoothing 0.05.
The YAML files define the remaining normalization and accumulation settings.

Each BindingDB seed selects its epoch by validation interaction AUROC+AUPR.
The fold then chooses the best of seeds 1/2/3, breaking exact seed ties toward
the smaller seed. Warm restarts wrap the standard cosine training loop; cold
restarts use the linear loop. The final `best.pt` is one model, not an ensemble.
DEKOIS target-mean interaction AUROC selects the screening checkpoint, with AUPR
as the tie-breaker. Exact epoch ties retain the earlier checkpoint.
Test tables are not read for checkpoint selection.

Training needs labeled training/validation tables and frozen features covering
their entities. Grouped screening requires anchor IDs. Warm and screening use
the positive index for alignment masking; cold DTI builds it from training rows.
Full benchmark tables, test-only features and released model weights are not
needed to start training.
