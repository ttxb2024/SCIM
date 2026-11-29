# SCIM

Sparse Conditional Interaction Modeling for drug-target interaction prediction.
This release contains the model implementation, pretrained inference checkpoints,
and evaluation resources for BindingDB and virtual screening. It is an inference
release, not a training-reproduction package.

## Install

```bash
python -m pip install -e .
```

Python 3.10, PyTorch 2.9.1, NumPy 1.26.4, pandas 2.1.4, scikit-learn 1.5.1,
Transformers 4.41.2 and RDKit 2023.9.6 are the reference versions. Install a
PyTorch build suitable for your hardware.

## Download

Download the required packages from [Releases](https://github.com/ttxb2024/SCIM/releases).
See [ASSETS.md](ASSETS.md) for package selection and extraction.
Precomputed features are supplied; no encoder download or other project is needed.

## BindingDB

Four settings are provided, with five checkpoints per setting. For one fold:

```bash
scim-evaluate-dti \
  --config configs/bindingdb/blind_start/fold0.yaml \
  --checkpoint results/dti/bindingdb/blind_start/fold0/best.pt \
  --output-dir runs/bindingdb/blind_start/fold0
```

Use `warm_start`, `drug_cold_start`, `protein_cold_start` or `blind_start` and
folds 0 through 4. Classification thresholds are selected on the supplied
validation table and frozen for the test table. Archived AUROC/AUPR summaries
are in [results/dti/metrics.csv](results/dti/metrics.csv).

## Virtual screening

One checkpoint scores both DUD-E and LIT-PCBA using the interaction head.

```bash
scim-evaluate-vs \
  --checkpoint results/virtual_screening/best.pt \
  --feature-dir features/virtual_screening/base \
  --test-csv data/virtual_screening/test/dude.csv \
  --test-ligand-feature-dir features/virtual_screening/dude_test_ligands \
  --output-dir runs/dude
```

For LIT-PCBA, substitute `pcba_base`, `lit_pcba.csv`,
`pcba_test_ligands`, and `runs/lit_pcba`. Optional `--shard-ordered` improves
feature locality. Use `--device cpu` for CPU evaluation.

| Benchmark | Targets | Mean AUROC | Mean AUPR | Mean BEDROC (80.5) |
|---|---:|---:|---:|---:|
| DUD-E | 102 | 0.824907 | 0.416689 | 0.491262 |
| LIT-PCBA | 15 | 0.568945 | 0.011319 | 0.044433 |

Metrics give each target equal weight. AUPR uses trapezoidal PR integration.
BEDROC preserves original-row order for equal scores; tie-averaged BEDROC is
0.479791 and 0.040263, respectively. Small floating-point differences from
hardware or batching can affect ties. Supplied raw scores are the exact source
for the archived metrics.

To reproduce metrics without model inference:

```bash
PYTHONPATH=src python tools/recompute_screening_metrics.py \
  --predictions results/virtual_screening/full_test/dude/predictions.csv.gz \
  --test-csv data/virtual_screening/test/dude.csv \
  --output-dir runs/recomputed/dude
```

## Implementation

See [docs/FORWARD.md](docs/FORWARD.md) for model computation. Checkpoints contain
only the model architecture, inference score settings and tensors. All released
checkpoints use learned Top-10% residue access and interaction-head scoring.
The evaluation tables and feature caches do not require local source datasets.

```bash
python -m pip install -e '.[test]'
pytest -q
```
