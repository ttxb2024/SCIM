# SCIM forward computation

## Inputs

Frozen ESM-2 produces protein residue embeddings
$H_P\in\mathbb{R}^{N_P\times d_P}$ and frozen ChemBERTa-2 produces ligand token
embeddings $H_D\in\mathbb{R}^{N_D\times d_D}$. Padding and special tokens are
masked and never participate in residue access or pooling. The pretrained
encoders are not updated during SCIM training.

## Probe initialization

Valid protein residues are mean-pooled and compressed into a global summary:

$$
g_P=\tanh\!\left(\operatorname{LN}(W_g\operatorname{MeanMask}(H_P))\right).
$$

The summary is added to each of $N_T$ learnable probe tokens $u_t$:

$$
z_t^{(0)}=u_t+W_u g_P.
$$

This gives every probe a protein-wide starting context while sparse access
controls subsequent residue-level messages.

## Shared SCIM blocks

The interaction and alignment pathways share one 10-block transformer backbone
with hidden size 256, eight attention heads and FFN size 1024. Self-attention and
feed-forward processing occur in every block. Protein updates occur in blocks
1, 3, 5, 7 and 9 in one-based notation.

The interaction pathway projects ligand tokens to 256 dimensions and processes
the joint sequence $[Z;T_D]$. Its self-attention conditions probe states on the
paired ligand before each protein update. The alignment pathway processes only
the protein-initialized probes. Each pathway computes its own residue access set.

## Sparse residue access

At the first protein update, projected probe queries and protein keys produce
multi-head affinity logits $S_{thi}$. A residue score aggregates affinity over
all probes and heads:

$$
s_i=\log\sum_{t,h}\exp(S_{thi}).
$$

For $N_P$ valid residues and budget $\rho$, SCIM keeps

$$
K=\max(1,\lceil\rho N_P\rceil)
$$

positions with the largest scores. Training and inference use the same hard
Top-K rule. Later protein-update blocks reuse the selected positions and
recompute attention affinities and within-set weights.

## Coupled attention

Within one head, attention over selected residues yields

$$
\bar{k}_{th}=\sum_{i\in\mathcal K}a_{thi}k_{hi}.
$$

Rather than transmitting an attention-weighted residue value, SCIM forms a
relation message by multiplicatively coupling the receiving query and selected
protein key:

$$
r_{th}=q_{th}\odot\bar{k}_{th}.
$$

Head relations are concatenated, projected to a 32-dimensional message code,
normalized, activated and projected back to 256 dimensions:

$$
m_t=W_{\mathrm{up}}\operatorname{GELU}
\left(\operatorname{LN}(W_{\mathrm{down}}r_t)\right).
$$

Sparse access limits where protein evidence enters; multiplicative coupling
makes the transmitted content conditional on the receiving probe state.

## Inference outputs

The interaction head returns two logits for each pair. The released scoring rule
uses their difference, $s=\ell_1-\ell_0$. Higher scores indicate stronger
predicted interaction. Alignment outputs remain part of the model implementation
but are not combined with the released interaction score.

BindingDB checkpoints use 16 probes and 640/384-dimensional protein/ligand
features. The virtual-screening checkpoint uses 64 probes and
1280/768-dimensional features. Both use a 10% access budget, a 32-dimensional
global protein summary and 32-dimensional messages. Padding and special tokens
are excluded. The inference settings embedded in each checkpoint are
authoritative.
