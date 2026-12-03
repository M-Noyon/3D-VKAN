# 3D-VKAN: An Explainable Volumetric Mamba-KAN Fusion Network for Multi-Modal Brain Tumor Segmentation

Final Year Design Project, Department of Computer Science and Engineering, Daffodil International University (2026).

3D-VKAN segments brain tumors in 3D MRI. It places **Volumetric Mamba** blocks in the encoder to capture context across the whole brain volume at linear cost, and **3D Kolmogorov-Arnold Network (KAN)** layers in the bottleneck and decoder, whose learned functions can be plotted. A KAN-based **modality gate** weighs the MRI sequences that are present, so one model works with any combination of T1, T1ce, T2 and FLAIR. The project also tests how well a model trained on public BraTS data transfers to thick-slice clinical MRI from Bangladeshi hospitals, and how much local fine-tuning helps.

## Live demo

**Try 3D-VKAN in your browser:** https://huggingface.co/spaces/MRNoyon/3D-VKAN

Upload T1, T2 and FLAIR MRI files (.nii or .nii.gz), plus T1ce for Model B, and press **Run segmentation**. The model runs on your own computer, so no scan is uploaded anywhere. You can compare models, scroll through the slices, see the result in 3D, and get Dice scores if you also upload a tumor mask.

![3D-VKAN architecture](docs/figures/architecture.png)

## Highlights

- **Works with missing sequences and thick slices.** Trained with modality dropout and thick-slice simulation (3 to 6 mm).
- **BraTS 2021 (250 test patients).** Whole-tumor Dice of **0.917** with T1, T2 and FLAIR (Model A), comparable to a 3D U-Net of similar size trained in the same pipeline (0.915). With all four sequences, Model B reaches **0.919 / 0.907 / 0.845** for whole tumor, tumor core and enhancing tumor.
- **Local clinical MRI (21 test patients).** The BraTS-trained model scores about 0.93 on higher-quality scans but only 0.37 on thick-slice scans. Fine-tuning raises the thick-slice score to **0.56**, and BraTS pretraining followed by fine-tuning beats training on local data alone for both architectures (paired Wilcoxon test).
- **Explainable.** 3D Grad-CAM maps, plots of the learned KAN functions, and per-patient modality-gate weights.

Full numbers are in [docs/RESULTS.md](docs/RESULTS.md).

## Repository structure

```
3D-VKAN/
├── model/
│   └── vkan3d.py                     # 3D-VKAN in plain PyTorch (no compiled extensions)
├── notebooks/                        # Kaggle notebooks, in the order they were run
│   ├── 01_brats_3dvkan_modelA.ipynb  # BraTS training: 3D-VKAN, T1+T2+FLAIR -> whole tumor
│   ├── 02_brats_3dvkan_modelB.ipynb  # BraTS training: 3D-VKAN, four sequences -> WT, TC, ET
│   ├── 03_brats_unet_modelA.ipynb    # BraTS training: 3D U-Net baseline (same pipeline)
│   ├── 04_local_preprocessing.ipynb  # registration, 1 mm resampling, HD-BET skull stripping
│   ├── 05_local_pseudomask.ipynb     # SegResNet pseudo-masks for radiologist review
│   ├── 06_local_finetune_3dvkan.ipynb# three arms on local data: BraTS only / fine-tuned / local only
│   ├── 07_local_finetune_unet.ipynb  # the same three arms for the U-Net
│   ├── 08_local_modelB_3dvkan.ipynb  # Model B on local patients with T1ce
│   ├── 09_local_gradcam.ipynb        # 3D Grad-CAM on local test patients
│   └── 10_demo_3d_video.ipynb        # slice video, rotating 3D view, interactive 3D page
├── scripts/
│   └── check_brats_overlap.py        # checks a dataset for cases copied from BraTS 2021
├── docs/
│   ├── RESULTS.md                    # result tables
│   └── figures/                      # figures used in this README
├── data/README.md                    # expected data layout (no data is included)
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Quick start

All experiments were run on **Kaggle** with two NVIDIA T4 GPUs. Each notebook explains its own inputs at the top and saves everything it produces (checkpoints, split, metrics, figures) in one results archive. Every notebook can resume from its own output, so long runs can be split over several sessions.

1. **BraTS training.** Create a Kaggle notebook from `01`, `02` or `03`, attach the BraTS 2021 training data, choose *GPU T4 x2* and run all. One 30-epoch run takes about 14 to 16 GPU hours, usually split over two sessions.
2. **Local data.** Prepare your scans as described in [data/README.md](data/README.md), then run `04` (preprocessing) and `05` (pseudo-masks for review).
3. **Local experiments.** Run `06` and `07` with the local dataset and the matching BraTS run attached; `08` for Model B. All of them use the same fixed patient split.
4. **Explanations and demo.** Run `09` for Grad-CAM maps and `10` for videos and an interactive 3D view.

Using the model on its own:

```python
import torch
from model.vkan3d import VKAN3D

net = VKAN3D(in_channels=3, out_channels=1)          # Model A: T1, T2, FLAIR -> whole tumor
x = torch.randn(1, 3, 128, 128, 128)                 # a missing sequence is passed as a channel of zeros
logits = net(x)                                      # (1, 1, 128, 128, 128)
print(sum(p.numel() for p in net.parameters()) / 1e6, "M parameters")
```

## Method in brief

- **Input:** z-score normalized volumes cropped to the brain; a missing sequence becomes an empty channel.
- **Modality fusion:** a separate convolutional stem per sequence and a KAN gate that weighs the sequences present.
- **Encoder:** residual convolution blocks at full and half resolution; residual blocks plus Volumetric Mamba blocks at 1/4 and 1/8 resolution. Each Mamba block scans the volume along X, Y and Z in both directions.
- **Bottleneck and decoder:** 3D KAN blocks at 1/16, 1/8 and 1/4 resolution; convolution blocks at the two finest levels; additive skip connections.
- **Training:** soft Dice + binary cross-entropy, AdamW, cosine schedule, mixed precision, modality dropout and thick-slice simulation.
- **Local experiment:** three arms on one fixed test set: the BraTS model unchanged, a model trained only on local data, and the BraTS model fine-tuned on local data.

![Three-arm design](docs/figures/three_arms.png)

## Explainability

| Grad-CAM (BraTS test patient) | Learned KAN gate functions |
|---|---|
| ![Grad-CAM](docs/figures/gradcam_brats_example.png) | ![KAN functions](docs/figures/kan_gate_functions.png) |

## Data availability and ethics

- **BraTS 2021** is public and must be obtained from its official source under its own terms.
- **The local clinical data is not included and will not be shared.** It comes from Bangladeshi hospitals, was anonymized before reaching the team, and may only be used for this research. Patient codes in the notebooks (for example `Patient_006`) are anonymous study codes.
- During the project, an audit found and removed cases that had been derived from public datasets, duplicate patients and tumor-free scans. `scripts/check_brats_overlap.py` is the tool used for the first of these checks.
- This is a research prototype, **not a medical device**, and must not be used for diagnosis.

## Limitations

The local test set is small (21 patients, 9 of them thick-slice), and the thick-slice test labels are radiologist-approved pseudo-masks rather than masks drawn from scratch. Each configuration was trained once, so the variation between random seeds is not reported. See the report for the full discussion.

## Citation

If you use this code, please cite the project (see [CITATION.cff](CITATION.cff)).

## Authors

- Md. Motiur Rahman Noyon (ID 0242310005101754)
- Mahir Faisal Sowud (ID 0242310005101273)

Supervisor: Amit Chakraborty Chhoton, Assistant Professor, Department of CSE, Daffodil International University.

## Acknowledgements

We thank the radiologist who reviewed the scans and masks, and the hospitals that shared anonymized MRI data. This work builds on BraTS, MONAI, HD-BET and the original Mamba and KAN papers.

## License

Code is released under the MIT License (see [LICENSE](LICENSE)). The datasets are not covered by this license.
