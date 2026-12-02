# Data

No data is included in this repository.

## BraTS 2021

Download the BraTS 2021 Task 1 training data (1,251 patients) from its official source and attach it to the BraTS notebooks on Kaggle. The notebooks find the files automatically and save the patient split (876 / 125 / 250, seed 2021) as `split.json`, so all models use the same patients.

## Local clinical data (private)

The local data used in the project is not public. To run the local notebooks on your own data, arrange it like this:

```
local_dataset/
├── 3_modal/
│   └── Patient_001/
│       ├── Patient_001_t1.nii.gz
│       ├── Patient_001_t2.nii.gz
│       ├── Patient_001_flair.nii.gz
│       └── Patient_001_seg.nii.gz          # radiologist mask (labels 1, 2, 4)
├── 4_modal/
│   └── patient_1/ ...                      # also patient_1_t1ce.nii.gz
└── 2_modal/
    └── P_01/
        ├── P_01_t1.nii.gz
        ├── P_01_t2.nii.gz
        └── P_01_pseudo_clean.nii.gz        # approved pseudo-mask instead of _seg
```

Rules the notebooks rely on:

- Every file name starts with the patient ID, followed by `_t1`, `_t1ce`, `_t2`, `_flair`, `_seg`, `_pseudo_clean` or `_pseudo_clean_wt`.
- Use the preprocessed scans from notebook `04` (registered, 1 mm, skull-stripped), not raw scans.
- A patient ID may appear in only one folder; the notebooks stop with an error if it appears twice.
- Never commit patient data to this repository.
