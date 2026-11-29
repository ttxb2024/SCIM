# SCIM

Sparse Conditional Interaction Modeling for drug-target interaction prediction.
Includes training and evaluation code for BindingDB, DUD-E and LIT-PCBA.

## Install

Use Python 3.10 or newer and a PyTorch build suitable for your hardware.

```bash
python -m pip install -e .
```

## Resources

Data, frozen features and checkpoints are distributed through
[Releases](https://github.com/ttxb2024/SCIM/releases), separately from the code.
Place the Release's `ASSET_MANIFEST.json` in the project root, then download
and extract each required group:

```bash
python scripts/download_assets.py --asset-dir downloads --group scim-data --download
```

Groups: `scim-data`, `scim-checkpoints`, `scim-features-bindingdb`,
`scim-features-screening-train`, `scim-features-dude`, `scim-features-lit-pcba`
and optional `scim-predictions`. Extraction fills `data/`, `features/` and
`results/`. DUD-E evaluation also uses the shared screening-training features.

## Train

```bash
scim-train --config configs/bindingdb/blind_start/fold0.yaml
scim-train --config configs/virtual_screening.yaml
```

BindingDB settings are `warm_start`, `drug_cold_start`, `protein_cold_start`
and `blind_start`, each with folds 0-4. Training settings are in the YAML files.

## Evaluate

BindingDB:

```bash
scim-evaluate-dti \
  --config configs/bindingdb/blind_start/fold0.yaml \
  --checkpoint results/bindingdb/blind_start/fold0/best.pt \
  --output-dir runs/bindingdb/blind_start/fold0
```

DUD-E:

```bash
scim-evaluate-vs \
  --checkpoint results/virtual_screening/best.pt \
  --feature-dir features/virtual_screening/base \
  --test-csv data/virtual_screening/test/dude.csv \
  --test-ligand-feature-dir features/virtual_screening/dude_test_ligands \
  --output-dir runs/dude
```

For LIT-PCBA, replace `base`, `dude.csv`, `dude_test_ligands` and `runs/dude`
with `pcba_base`, `lit_pcba.csv`, `pcba_test_ligands` and `runs/lit_pcba`.
Both screening datasets use the same checkpoint. Results are under `results/`.
