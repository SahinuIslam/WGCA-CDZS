<<<<<<< HEAD
# WGCA-CDZS

This is the official implementation of **"Wavelength-Grounded Class-Conditional Alignment for Cross-Domain Zero-Shot Hyperspectral Image Classification"**.

## 🔗 Pretrained Weights and Data

Download the files below and place them next to the code, as shown in the Data section.

| File | Contents | Google Drive |
|---|---|---|
| `HyperSL_weights/10_base_mask95_checkpoint.pt` | Pretrained HyperSL spectral encoder. It stays frozen during training. | https://drive.google.com/file/d/1S2kNHxHG4ARgfqnaXudLTztfU7sfvN7t/view?usp=sharing |
| `Data/` | Chikusei, Indian Pines, Salinas and Houston 2013 scenes, with the `wavelengths/` files. | https://drive.google.com/file/d/1S2kNHxHG4ARgfqnaXudLTztfU7sfvN7t/view?usp=sharing |
| `ckpt_GCC/` | Trained checkpoints, to run Stage 2 without training Stage 1. | https://drive.google.com/file/d/1wVPZa4JjTst1Bwpe4Kzi4TZ_m9Tv0mT2/view?usp=sharing |


## 📎 Overview

- A model is trained on a fully labelled source scene (Chikusei) and applied to a target scene captured by a **different sensor** (Indian Pines, Salinas or Houston 2013).
- In the target scene, 10 classes have only **five labelled pixels** each (seen classes, IR task), and the other 5–6 classes have **no labels at all** (unseen classes, R task). Every pixel must be classified, and the score that matters is the accuracy on the unseen classes.
- WGCA-CDZS works in two stages. **Stage 1** learns from the labelled data and aligns the two scenes class by class. **Stage 2 (CGR)** refines the unseen-class pixels without labels, using their spatial neighbours, contrastive learning and clustering.

## 🛠️ Features

- **One network for any sensor:** every band is read at its physical wavelength (in nm) by the frozen HyperSL encoder, so sensors with 128 to 204 bands share one network, with no sensor-specific layers.
- **Spatial–spectral attention:** three attention stages with the MambaHSI block layout, over the 81 pixels of each 9×9 patch and 8 spectral group tokens.
- **Class-conditional alignment:** one critic per task sees the domain-invariant feature together with the predicted class. Each sample is weighted by its prediction confidence, ω = 1 − H(p) / log K, so alignment grows as the classifier becomes confident.
- **Label-free refinement:** an 8-neighbour pixel graph with a GraphSAGE layer, trained with graph, contrastive, entropy and cluster-balance losses. Warm-started K-Means gives the unseen-class labels.
- **Leakage-free protocol:** unseen-class labels are used only for scoring, to match clusters to class names (Hungarian algorithm). Stage 1 checkpoints are selected on seen-class accuracy.
- **Checked before it runs:** a preflight check tests the data, the wavelength files, the network wiring and the gradient flow before any long training. Training resumes from its last checkpoint after an interruption.


## ⚙️ Installation

The code runs in a local Python environment (Python 3.10 to 3.13) and needs an NVIDIA GPU with CUDA.

```bash
conda create -n wgca-cdzs python=3.12 -y
conda activate wgca-cdzs

pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

A plain virtual environment works too (`python -m venv .venv`, then activate it). On Linux, `pip install -r requirements.txt` on its own already installs the CUDA 12.4 build of PyTorch.

## 📁 Data

```
WGCA-CDZS/
├── Data/
│   ├── Chikusei/
│   │   ├── HyperspecVNIR_Chikusei_20140729.mat
│   │   └── HyperspecVNIR_Chikusei_20140729_Ground_Truth.mat
│   ├── IndianPines/
│   │   ├── indian_pines_corrected.mat
│   │   └── indian_pines_gt.mat
│   ├── Salinas/
│   │   ├── salinas_corrected.mat
│   │   └── salinas_gt.mat
│   ├── Houston/
│   │   ├── Houston.mat
│   │   └── Houston_GT.mat
│   └── wavelengths/
│       ├── Chikusei_wavelengths.npy
│       ├── IndianPines_wavelengths.npy
│       ├── Salinas_wavelengths.npy
│       └── Houston13_wavelengths.npy
└── HyperSL_weights/
    └── 10_base_mask95_checkpoint.pt
```

- `Data/wavelengths/` holds the real band-centre wavelength of every band in nanometres. Each file is checked against the sensor's band count and range when it is loaded.
- On the first run, `run.py` builds the Chikusei source patches once (`Data/Chikusei/Chikusei_imdb_128.pickle`). This takes 20–60 minutes and about 12 GB of RAM.
- Files in other places can be passed with `--data-root` and `--hypersl-ckpt`.

## 🚀 Usage

`run.py` runs one class split from start to finish: environment check, preflight, Stage 1, Stage 2, scores and classification maps.

```bash
python run.py 


### Outputs

- `ckpt_GCC/<target>/seed<i>_attn3g8_condent_s<seed>/`: trained weights, training state and run record.
- `logs/`: the Stage 1 (`s1_*`) and Stage 2 (`s2_*`) logs, and `pip_freeze.txt`.
- `results/`: loss and evaluation histories, and `maps/` with the classification maps as PDF files.
- `runlogs/`: one record per run. `backbone_report/`: the comparison report.

## 🗂️ Code

| File | Contents |
|---|---|
| `run.py` | runs one split end to end |
| `config.py` | all settings: paths, seeds, datasets, hyperparameters |
| `prepare_chikusei.py` | builds the Chikusei source patches (one time) |
| `preflight.py` | checks data, wavelengths, wiring and gradient flow before training |
| `run_stage1.py` | Stage 1 (The entire Stage 1 is referred to as WMCA) training and checkpoint selection |
| `run_stage2.py` | Stage 2 (CGR) refinement, scores and maps |
| `hypersl_mamba_bridge.py` | HyperSL spectral encoder and the spatial–spectral attention stages |
| `model/wgca_cdzs.py` | the WGCA-CDZS model: extractors, critics, heads, graph layer and losses |
| `model/networks.py`, `model/utils/` | network blocks and loss helpers |
| `ckpt.py`, `runlog.py` | checkpoint selection and resume, run records |
| `aug.py`, `split_rules.py`, `self_utils.py`, `classmap.py` | augmentation, class split, data loading, classification maps |
| `compare_backbones.py`, `audit_checkpoints.py` | comparison of runs, checkpoint audit |

```
WGCA-CDZS/
├── README.md
├── requirements.txt
├── run.py                       # runs one split end to end
├── config.py                    # all settings: paths, seeds, datasets, hyperparameters
├── prepare_chikusei.py          # builds the Chikusei source patches (one time)
├── preflight.py                 # checks data, wavelengths, wiring and gradients before training
├── run_stage1.py                # Stage 1 (WMCA) training and checkpoint selection
├── run_stage2.py                # Stage 2 (CGR) refinement, scores and maps
├── hypersl_mamba_bridge.py      # HyperSL encoder and spatial–spectral attention stages
├── model/
│   ├── __init__.py
│   ├── wgca_cdzs.py             # the WGCA-CDZS model: extractors, critics, heads, graph layer, losses
│   ├── networks.py              # network blocks
│   └── utils/
│       ├── __init__.py
│       ├── infonce.py           # contrastive loss
│       └── knn_monitor.py       # k-NN monitor (from ProPos)
├── ckpt.py                      # checkpoint selection and resume
├── runlog.py                    # run records
├── aug.py                       # augmentation
├── split_rules.py               # seen/unseen class split
├── self_utils.py                # data loading helpers
├── classmap.py                  # classification maps (PDF)
├── compare_backbones.py         # compares runs seed by seed
├── audit_checkpoints.py         # checks that checkpoints were really loaded
├── gen_adj.py                   # original adjacency script (not used by run.py)
│
├── Data/                        
├── HyperSL_weights/             
│
├── ckpt_GCC/                    # checkpoints
├── logs/                        # Stage 1 and Stage 2 logs
├── results/                     # histories and classification maps
├── runlogs/                     # run records
├── backbone_report/             # comparison report
└── result/                      # the original code's output folder
```


## 🔁 Reproducibility

The reported results were produced with PyTorch 2.6.0 and CUDA 12.4. The preflight check warns if another PyTorch version is installed, because attention kernels can differ between versions. Training on a GPU is not bit-for-bit deterministic, so a new run gives close but not identical numbers.
=======
# WGCA-CDZS
>>>>>>> origin/main
