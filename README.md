# GraphPGE

GraphPGE is a gene-centric graph transformer for predicting gene expression from candidate
cis-regulatory elements (cCREs). It retains the convolutional feature stem used by ScPGE and
adds learned genomic-distance and edge-feature biases, relevance gating, and gene-query pooling.

This repository contains the core model, training/evaluation scripts, and the two matched-input
benchmark adapters described in the accompanying study. It does **not** contain genomic data,
trained checkpoints, manuscript files, figures, or third-party model source. The repository is
intended to support review and reproduction from locally prepared HDF5 shards.

## Repository contents

- `model_graph.py`: GraphPGE model and feature stem.
- `train_graph.py`, `test_graph.py`: training, validation, and held-out test evaluation.
- `datasets_graph.py`, `losses.py`: HDF5 input reader and training objectives.
- `benchmarks/train_epinformer_matched.py`: matched-data adaptation using the official
  [EPInformer](https://github.com/pinellolab/EPInformer) implementation.
- `benchmarks/train_graphreg_style.py`: a cCRE-level sparse GAT adaptation inspired by
  GraphReg. This is **not** the original genome-bin/CAGE GraphReg pipeline.

## Environment

Python 3.10 or later is recommended. Install the core dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install -r requirements.txt
```

For GPU training, install the PyTorch build matching the local CUDA driver, following the
[PyTorch installation guide](https://pytorch.org/get-started/locally/).

The benchmark adapters additionally need pandas and scikit-learn:

```bash
python -m pip install -r requirements-benchmarks.txt
```

## Input data

The scripts expect one directory per cell line containing `tr_*.hdf5`, `va_*.hdf5`, and
`te_*.hdf5` shards. The HDF5 datasets are:

| Key | Description | Shape (per shard) |
|---|---|---|
| `seq` | DNA one-hot sequence | `[N, 4, M, 600]` |
| `motif` | HOCOMOCO motif features | `[N, 1, M, 600]` |
| `fea` | Four chromatin tracks | `[N, 4, M, 600]` |
| `exp` | `log10(1 + TPM)` expression target | `[N]` or `[N, 1]` |
| `dis` | Genomic coordinate for each promoter/cCRE token | `[N, M]` |
| `loop` | Promoter/cCRE contact features; optional for loop-free runs | `[N, M, M]` |

Here `M = m + 1`, where `m` is the number of candidate cCREs and the extra token represents
the promoter. The train, validation, and test shards must use the same gene order and chromosome
split across methods. Data are not redistributed here; see the original [ScPGE repository]
(https://github.com/turningpoint1988/ScPGE) and the data sources cited in the study for input
preparation. Check all data use and redistribution terms before sharing processed shards.

## Train and evaluate GraphPGE

```bash
python train_graph.py \
  -d /path/to/Human-DATA10-LP/K562 \
  -c results/K562/seed666 \
  -b 64 --steps 3000 --pre-step 1500 --seed 666

python test_graph.py \
  -d /path/to/Human-DATA10-LP/K562 \
  -c results/K562/seed666 \
  -n K562 -b 64
```

The exact available flags can be reviewed with `python train_graph.py --help` and
`python test_graph.py --help`. Use separate checkpoint directories for different seeds and
model variants.

## Matched external architecture benchmarks

The benchmark adapters use the same local HDF5 shards, labels, and split. Results should be
described as matched-input adaptations, not as exact reproductions of the original pipelines.

### EPInformer-v2

Clone the official implementation separately (it is not vendored here):

```bash
git clone https://github.com/pinellolab/EPInformer.git external/EPInformer
```

Then run, for example:

```bash
python benchmarks/train_epinformer_matched.py \
  --epinformer-root external/EPInformer \
  --data-root /path/to/Human-DATA10-LP \
  --gm-data-root /path/to/Human-DATA10-GM-LP \
  --out-root results/external \
  --cell K562 --seed 666 --steps 3000 --batch-size 64
```

The adapter centers each available 600-bp cCRE sequence in a zero-padded 2-kb input, uses a
local DNase/H3K27ac activity proxy and the available promoter–cCRE contact features, and omits
the original ABC candidate-enhancer construction and full multi-assay pipeline. Its activity
encoder pretraining uses training and validation cCRE tracks; test data are not used.

### GraphReg-inspired sparse cCRE GAT

```bash
python benchmarks/train_graphreg_style.py \
  --data-root /path/to/Human-DATA10-LP \
  --gm-data-root /path/to/Human-DATA10-GM-LP \
  --out-root results/external \
  --cell K562 --seed 666 --steps 3000 --batch-size 64
```

This is a cCRE-node graph-attention adaptation using the GraphPGE feature stem and local/contact
edges. It is not the original GraphReg implementation, which uses a different genome-bin,
contact-map, and expression-input setup.

## Reproducibility notes

The manuscript reports four seeds (666–669) per cell line for the matched benchmarks, selecting
checkpoints by validation MSE. Results are descriptive across seeds. Adapted methods and their
input differences should be reported explicitly; these experiments are not independent-lab
validation. Do not compare published headline scores from different datasets or splits as if they
were matched test results.

## Citation

Please cite the GraphPGE study and the relevant original methods (ScPGE, EPInformer, and
GraphReg) when using this code. See `CITATION.cff` for the GraphPGE citation metadata.
