# WGCA-CDZS

This repository contains the official implementation of **"Wavelength-Grounded Class-Conditional Alignment for Cross-Domain Zero-Shot Hyperspectral Image Classification."**

## Pretrained Weights and Data

Download the following files and place them in the corresponding directories shown in the [Data](#data) section.

| File/Directory | Description | Download |
|---|---|---|
| `HyperSL_weights/10_base_mask95_checkpoint.pt` | Pretrained HyperSL spectral encoder (frozen during training). | [Google Drive](https://drive.google.com/file/d/1S2kNHxHG4ARgfqnaXudLTztfU7sfvN7t/view?usp=sharing) |
| `Data/` | Chikusei, Indian Pines, Salinas and Houston 2013 datasets, including wavelength files. | [Google Drive](https://drive.google.com/file/d/1S2kNHxHG4ARgfqnaXudLTztfU7sfvN7t/view?usp=sharing) |
| `ckpt_GCC/` | Trained checkpoints for running Stage 2 without repeating Stage 1 training. | [Google Drive](https://drive.google.com/file/d/1wVPZa4JjTst1Bwpe4Kzi4TZ_m9Tv0mT2/view?usp=sharing) |

## Overview

- The model is trained on a fully labelled source scene (Chikusei) and evaluated on target scenes acquired by different sensors: Indian Pines, Salinas or Houston 2013.
- For each target scene, 10 classes are treated as seen classes (IR), with five labelled pixels per class. The remaining 5–6 classes are treated as unseen classes (R), with no labelled target samples available during training.
- The objective is to classify all target pixels, with particular emphasis on zero-shot recognition of the unseen classes.
- WGCA-CDZS consists of two stages. **Stage 1 (WMCA)** performs wavelength-aware class-conditional alignment using labelled source data and the available target labels. **Stage 2 (CGR)** refines the target predictions through spatial graph learning, contrastive learning and clustering, without using unseen-class labels during training.

## Features

- **Wavelength-aware spectral encoding:** Each spectral band is represented using its physical wavelength (nm) through a frozen HyperSL encoder. This allows the same model architecture to process sensors with different numbers of spectral bands, including the 128–204-band configurations considered in this work.
- **Spatial-spectral attention:** Three attention stages follow the MambaHSI block layout, operating on the 81 spatial tokens from each 9 × 9 patch and eight spectral group tokens.
- **Class-conditional alignment:** Domain critics operate on domain-invariant features together with predicted class information. Samples are weighted according to prediction confidence, \(\omega = 1 - H(p)/\log K\), allowing the alignment strength to increase as predictions become more confident.
- **Graph-based refinement:** An eight-neighbour pixel graph and a GraphSAGE layer are used alongside graph, contrastive, entropy and cluster-balance losses. K-Means initialization provides the starting clusters for unseen-class refinement.
- **Leakage-free evaluation:** Unseen-class labels are reserved for evaluation and cluster-to-class matching using the Hungarian algorithm. Stage 1 checkpoints are selected using seen-class accuracy.
- **Preflight validation and checkpoint recovery:** A preflight check examines the data, wavelength files, model wiring and gradient flow before training. Training can resume from the latest saved checkpoint after an interruption.

## Installation

The implementation uses Python 3.10–3.13 and requires an NVIDIA GPU with CUDA support.

Create and activate the environment:

```bash
conda create -n wgca-cdzs python=3.12 -y
conda activate wgca-cdzs
```

Install PyTorch and the remaining dependencies:

```bash
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

pip install -r requirements.txt
```

A standard Python virtual environment can also be used:

```bash
python -m venv .venv
```

On Linux, the requirements file can be installed directly using `pip install -r requirements.txt`, which installs the specified CUDA 12.4 PyTorch build.

## Data

Place the downloaded datasets and pretrained weights in the following structure:

```text
WGCA-CDZS/
│
├── Data/
│   ├── Chikusei/
│   │   ├── HyperspecVNIR_Chikusei_20140729.mat
│   │   └── HyperspecVNIR_Chikusei_20140729_Ground_Truth.mat
│   │
│   ├── IndianPines/
│   │   ├── indian_pines_corrected.mat
│   │   └── indian_pines_gt.mat
│   │
│   ├── Salinas/
│   │   ├── salinas_corrected.mat
│   │   └── salinas_gt.mat
│   │
│   ├── Houston/
│   │   ├── Houston.mat
│   │   └── Houston_GT.mat
│   │
│   └── wavelengths/
│       ├── Chikusei_wavelengths.npy
│       ├── IndianPines_wavelengths.npy
│       ├── Salinas_wavelengths.npy
│       └── Houston13_wavelengths.npy
│
└── HyperSL_weights/
    └── 10_base_mask95_checkpoint.pt
```

- `Data/wavelengths/` contains the physical band-centre wavelengths (in nm) for each dataset. Each wavelength file is checked against the corresponding sensor's band count and wavelength range during loading.
- During the first run, `run.py` generates the Chikusei source patches and saves them as `Data/Chikusei/Chikusei_imdb_128.pickle`. This preprocessing step takes approximately 20–60 minutes and requires around 12 GB of RAM.
- Alternative dataset and checkpoint locations can be specified using `--data-root` and `--hypersl-ckpt`.

## Usage

The main entry point is `run.py`, which executes one class split from start to finish, including environment checks, preflight validation, Stage 1 training, Stage 2 refinement, evaluation and classification map generation.

Run the following command:

```bash
python run.py
```

### Outputs

The experiments generate the following outputs:

- `ckpt_GCC/<target>/seed<i>_attn3g8_condent_s<seed>/`: Model checkpoints, training states and run records.
- `logs/`: Stage 1 (`s1_*`) and Stage 2 (`s2_*`) logs, along with `pip_freeze.txt`.
- `results/`: Training histories, evaluation results and classification maps in PDF format.
- `runlogs/`: Individual run records.
- `backbone_report/`: Backbone comparison reports.

## Code Structure

```text
WGCA-CDZS/
│
├── README.md
├── requirements.txt
│
├── run.py                      # Runs one split end-to-end
├── config.py                   # Paths, seeds, datasets and hyperparameters
├── prepare_chikusei.py         # Builds Chikusei source patches (one time)
├── preflight.py                # Checks data, wavelengths, wiring and gradients
├── run_stage1.py               # Stage 1 (WMCA) training and checkpoint selection
├── run_stage2.py               # Stage 2 (CGR) refinement, scores and maps
├── hypersl_bridge.py           # HyperSL encoder and spatial-spectral attention
│
├── model/
│   ├── __init__.py
│   ├── wgca_cdzs.py             # WGCA-CDZS model: extractors, critics, heads,
│   │                            # graph layer and losses
│   ├── networks.py              # Network blocks
│   └── utils/
│       ├── __init__.py
│       ├── infonce.py           # Contrastive loss
│       └── knn_monitor.py       # k-NN monitor (from ProPos)
│
├── ckpt.py                      # Checkpoint selection and resume
├── runlog.py                    # Run records
├── aug.py                       # Data augmentation
├── split_rules.py               # Seen/unseen class split
├── self_utils.py                # Data loading helpers
├── classmap.py                  # Classification maps (PDF)
├── compare_backbones.py         # Seed-by-seed backbone comparison
├── audit_checkpoints.py         # Verifies checkpoint loading
├── gen_adj.py                   # Original adjacency script (not used by run.py)
│
├── Data/                        # Dataset files and wavelength information
├── HyperSL_weights/             # Pretrained HyperSL weights
├── ckpt_GCC/                    # Trained model checkpoints
├── logs/                        # Training logs
├── results/                     # Histories and classification maps
├── runlogs/                     # Run records
├── backbone_report/             # Backbone comparison reports
└── result/                      # Original code output folder
```

## Reproducibility

The reported experiments were conducted using PyTorch 2.6.0 and CUDA 12.4. The preflight check issues a warning when a different PyTorch version is detected, as attention kernels may behave differently across versions.