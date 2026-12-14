# GeoPROTACs: Structure-Equivariant Transformer for PROTAC Degradation Prediction

## Overview

This version builds on [drugparadigm/GeoPROTACs](https://github.com/drugparadigm/GeoPROTACs).

**GeoPROTACs** is a deep learning framework for predicting whether a PROTAC molecule will degrade its target protein. It combines 3D molecular graph learning with protein sequence embeddings, fusing both modalities through a cross-attention gating mechanism to output a binary degradation prediction (degrader / non-degrader).

The model takes the three structural components of a PROTAC — warhead, linker, and E3 ligase ligand — as 3D molecular graphs, and uses ESM-2 embeddings for the target protein and E3 ligase sequences. This checkout does not include trained weights. Supply a checkpoint or train the model first.

---

## Repository Structure

```
GeoPROTACs/
├── architecture.py            # Model definition: ProteinEncoder, MolecularGraphNet, BioActivityPredictor
├── convert_structures.py      # Converts SMILES to 3D mol2 files via Open Babel
├── data_loader.py             # Dataset class and batch collation
├── helpers.py                 # SequenceEmbedder (ESM-2) and SMILES→mol2 utility
├── inference.py               # Single-sample inference script (casestudy)
├── precompute_embeddings.py   # Pre-computes and caches ESM embeddings to disk
├── run_experiment.py          # Full training entry point
├── trainer.py                 # Training loop, evaluation, and checkpointing
├── environment.yml            # Conda environment specification
├── model/
│   └── MolBind-PROTAC_best.pt # Created by training
└── data/
    ├── 1979_samples.csv        # Full dataset (1979 PROTAC samples)
    ├── train.csv               # Training split
    ├── val.csv                 # Validation split
    ├── test.csv   # Test split
```

---

## Model Architecture

The `BioActivityPredictor` fuses five input streams through a cross-attention gating mechanism:

**Molecular inputs** (warhead, linker, E3 ligase ligand) are each processed by a `MolecularGraphNet` — an SE(3)-equivariant transformer that operates on 3D atomic graphs parsed from mol2 files. Atom types are embedded and passed through a `SE3Transformer` that respects rotational and translational symmetry.

**Protein inputs** (target POI, E3 ligase sequence) are encoded as per-residue ESM-2 representations (`esm2_t6_8M_UR50D`, layer 6) via the `SequenceEmbedder`, then projected to a shared latent dimension.

**Fusion** concatenates the three molecular vectors with each protein vector, then applies a symmetric cross-attention gate: each protein-molecule pair modulates the other's representation via sigmoid-gated attention weights. The gated representations are summed and passed through three dense layers to a binary classifier.

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/hemanthtiwari59-star/GeoProtacs.git
cd GeoProtacs
```

### 2. Create the Conda environment

```bash
conda env create -f environment.yml
conda activate se3-protacs
```

Key dependencies include PyTorch, PyTorch Geometric, `se3-transformer-pytorch`, `fair-esm`, RDKit, and Open Babel (`pybel`).

---

## Data Preparation

The dataset CSV (`data/1979_samples.csv`) contains one row per PROTAC with the following key columns:

| Column | Description |
|---|---|
| `compound id` | Compound identifier (can repeat across targets) |
| `warhead_smiles` | SMILES string for the target-binding warhead |
| `linker_smiles` | SMILES string for the linker |
| `e3_ligase_smiles` | SMILES string for the E3 ligase ligand |
| `target_sequence` | FASTA sequence of the protein of interest (POI) |
| `e3_ligase_sequence` | FASTA sequence of the E3 ligase |
| `label` | Binary label: 1 = degrader, 0 = non-degrader |
| `split` | `train` / `val` / `test` |

### Step 1 — Convert SMILES to 3D mol2 files

```bash
python convert_structures.py
```

This reads `data/1979_samples.csv`, generates 3D conformers for each PROTAC component using Open Babel, and saves them to `data/mol2_files/` with the naming convention `warhead_{compound_id}.mol2`, `linker_{compound_id}.mol2`, `e3_ligand_{compound_id}.mol2`.

### Step 2 — Pre-compute ESM-2 protein embeddings

```bash
python precompute_embeddings.py
```

This reads all sequences from `data/1979_samples.csv`, computes per-residue ESM-2 embeddings (deduplicating identical sequences), and saves them as `.pt` tensors to `data/esm/`. Files are keyed by sequence hash. Regenerate any earlier compound-based cache before training.

---

## Training

```bash
python run_experiment.py
```

Key hyperparameters (editable at the top of `run_experiment.py`):

| Parameter | Default | Description |
|---|---|---|
| `BATCH_SIZE` | 2 | Samples per batch |
| `NUM_EPOCHS` | 100 | Maximum training epochs |
| `BASE_LR` | 1e-4 | Initial learning rate (Adam) |
| `EXPERIMENT_NAME` | `MolBind-PROTAC` | Used for checkpoint and log file naming |

**Training details:**
- Optimizer: Adam with weight decay 1e-5
- Scheduler: `ReduceLROnPlateau` on validation AUROC (factor 0.5, patience 5)
- Loss: Cross-entropy with class weights `[0.816, 1.292]` to handle label imbalance
- Gradient accumulation: 8 steps (effective batch size = 16)
- Gradient clipping: max norm 1.0
- Early stopping: patience 10 epochs (based on validation AUROC)
Checkpoints are saved to `model/` and training logs to `log/`. TensorBoard logs are written to `runs/`.

```bash
tensorboard --logdir=runs
```

Evaluation metrics reported per epoch: Accuracy, AUROC, Precision, Recall, AUPR, MCC.

---

## Inference

Use the five sample files in data/casestudy or supply your own paths.

```bash
python inference.py \
  --ligase_smi data/casestudy/e3_ligase_ligand.smi \
  --ligase_fa  data/casestudy/e3_ligase.fa \
  --target_smi data/casestudy/warhead.smi \
  --target_fa  data/casestudy/target.fa \
  --linker_smi data/casestudy/linker.smi
```

**Input formats:**
- `.smi` files: one SMILES string per line (first line is used)
- `.fa` files: standard FASTA format (header lines starting with `>` are stripped)
The script prints the class and class-1 probability. It checks `model/MolBind-PROTAC.pt` first, then `model/MolBind-PROTAC_best.pt`. Use `--checkpoint PATH` to select another checkpoint.

## Notes

- Training and precomputation use the default CUDA device when available and CPU otherwise.
- The supplied splits overlap on some identical labeled inputs. Review the splits before reporting performance.
- Full sequences are used. Long sequences can exhaust memory.
- Atom types recognised by the graph parser are: `C, N, O, S, F, Cl, Br, I, P`. Atoms outside this set are mapped to an "unknown" index.
- Bond types recognised: single (`1`), double (`2`), triple (`3`), aromatic (`ar`), amide (`am`).
- ESM-2 embeddings are computed at layer 6 of `esm2_t6_8M_UR50D` (320-dimensional per residue).
