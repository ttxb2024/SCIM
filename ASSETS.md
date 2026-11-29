# Evaluation assets

Packages are available from the repository's
[Releases](https://github.com/ttxb2024/SCIM/releases).

| Package group | Contents | Needed for |
|---|---|---|
| `scim-checkpoints` | 20 BindingDB checkpoints and one shared screening checkpoint | Model inference |
| `bindingdb-evaluation` | Five-fold validation/test tables and frozen token features | BindingDB evaluation |
| `screening-tables` | Full DUD-E/LIT-PCBA test tables and compressed raw predictions | Screening metrics and inference |
| `dude-features` | DUD-E protein and ligand token features | DUD-E inference |
| `lit-pcba-features` | LIT-PCBA protein and ligand token features | LIT-PCBA inference |

Each package is a numbered split archive. Download every part of the chosen
group, plus `ASSET_MANIFEST.json` and `SHA256SUMS`. Parts of different groups
are independent. Run the following command from the repository root; it verifies
all parts and extracts only project-relative files:

```bash
python tools/extract_assets.py --asset-dir /path/to/downloads --group scim-checkpoints
```

Repeat with each needed group. On Windows, use the same Python command and a
Windows path. Raw-score metric reproduction needs only `screening-tables`.
Install the Python package before inference. Uncompressed full-test token
features are large; do not download them for metric-only verification.

Alternatively, download and extract a group in one command:

```bash
python tools/extract_assets.py --asset-dir downloads --group scim-checkpoints --download
```

BindingDB features use ESM-2 `facebook/esm2_t30_150M_UR50D` and
`DeepChem/ChemBERTa-77M-MLM`. Screening features use ESM-2
`facebook/esm2_t33_650M_UR50D` and `DeepChem/ChemBERTa-100M-MLM`.
Protein/ligand inputs are capped at 1024/256 tokens; padding and special tokens
are masked. Cache subsets retain the original tensors, not newly encoded inputs.
