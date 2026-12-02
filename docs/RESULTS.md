# Results

All numbers come from the result archives of the runs described in the report. Dice is the mean over test patients unless stated otherwise.

## BraTS 2021, Model A (T1, T2, FLAIR -> whole tumor), 250 test patients

| Inputs | 3D-VKAN Dice (1 mm) | 3D U-Net Dice (1 mm) | 3D-VKAN Dice (5 mm) | 3D U-Net Dice (5 mm) |
|---|---|---|---|---|
| T1 | 0.747 | 0.748 | 0.727 | 0.731 |
| T2 | 0.854 | 0.859 | 0.837 | 0.839 |
| FLAIR | 0.902 | 0.889 | 0.880 | 0.869 |
| T1 + T2 | 0.865 | 0.872 | 0.843 | 0.852 |
| T1 + FLAIR | 0.907 | 0.904 | 0.884 | 0.881 |
| T2 + FLAIR | 0.916 | 0.910 | 0.895 | 0.893 |
| T1 + T2 + FLAIR | **0.917** | 0.915 | 0.895 | 0.896 |

"5 mm" means simulated 5 mm slices. With all three sequences the difference between the two models is 0.002 (95% bootstrap CI -0.002 to 0.005): the two architectures perform comparably. 3D-VKAN has 5.52 M parameters, the U-Net 5.75 M.

![BraTS comparison](figures/brats_compare.png)

## BraTS 2021, Model B (T1, T1ce, T2, FLAIR -> WT, TC, ET)

| Inputs | WT | TC | ET |
|---|---|---|---|
| All four sequences | 0.919 | 0.907 | 0.845 |
| T1ce + T2 + FLAIR | 0.918 | 0.901 | 0.843 |
| T1 + T2 + FLAIR (no T1ce) | 0.911 | 0.690 | 0.508 |

Median HD95 with all four sequences: 2.4 / 2.2 / 1.4 mm. Without T1ce, tumor core and enhancing tumor drop sharply.

## Local clinical MRI, Model A, 21 test patients

| Arm | 3D-VKAN: all | 3D-VKAN: thick-slice (9) | 3D-VKAN: radiologist masks (12) | U-Net: all | U-Net: thick-slice | U-Net: radiologist masks |
|---|---|---|---|---|---|---|
| BraTS only | 0.693 | 0.372 | 0.933 | 0.701 | 0.395 | 0.930 |
| Local only | 0.713 | 0.477 | 0.891 | 0.705 | 0.484 | 0.871 |
| BraTS -> fine-tuned | **0.775** | **0.560** | 0.937 | 0.759 | 0.521 | 0.938 |

Paired comparisons (Wilcoxon signed-rank test):

| Comparison | Model | Mean difference | 95% CI | p | Patients better |
|---|---|---|---|---|---|
| Fine-tuned vs local only | 3D-VKAN | +0.062 | +0.016 to +0.117 | 0.0002 | 18 / 21 |
| Fine-tuned vs local only | 3D U-Net | +0.054 | +0.009 to +0.117 | 0.035 | 16 / 21 |
| Fine-tuned vs BraTS only | 3D-VKAN | +0.083 | +0.001 to +0.182 | 0.13 | 14 / 21 |
| 3D-VKAN vs U-Net (fine-tuned) | both | +0.016 | -0.008 to +0.042 | 0.24 | - |

![Local results](figures/local_compare.png)

## Local clinical MRI, Model B, 8 test patients with T1ce

| Region | BraTS only | Fine-tuned |
|---|---|---|
| Whole tumor | 0.953 | 0.954 |
| Tumor core | 0.926 | 0.902 |
| Enhancing tumor | 0.885 | 0.882 |

No difference is statistically significant. These are higher-quality scans, so the BraTS model already works well on them.
