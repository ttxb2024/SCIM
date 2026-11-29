# Assets

Asset publication is pending review. No Release upload is running.
The final release will have three independently downloadable package groups:

| Group | Contents |
|---|---|
| `scim-checkpoints` | 20 BindingDB checkpoints and one shared screening checkpoint |
| `scim-data` | Training, validation and test tables, positive indices and raw screening scores |
| `scim-features` | One shared feature collection for training and evaluation |

Different encoder dimensions and indexed stores retain separate subdirectories
under `features/`. Training and inference use the same tensors; a separate
evaluation-only feature copy is not required. BindingDB uses ESM-2 150M /
ChemBERTa-2 77M; screening uses ESM-2 650M / ChemBERTa-2 100M.

Packages will be split into numbered parts, with a common `ASSET_MANIFEST.json`
and `SHA256SUMS`. After publication, download every part of the required group
and run:

```bash
python tools/extract_assets.py --asset-dir downloads --group scim-features
```

The same command works on Windows. Optional `--download` will download missing
parts from the release identified by the final manifest. Large feature packages
are unnecessary for reproducing metrics from published raw predictions.
