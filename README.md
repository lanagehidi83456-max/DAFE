# DAFE: Diffusion-Augmented Framework for Explainable Crash-Factor Analysis

Code accompanying the manuscript (PLOS ONE, PONE-D-26-28027).

## Contents
- `01_main_evaluation.py` — main evaluation pipeline: TabDiff-augmented training (synthetic + 2x original), 10 random seeds, held-out test set; produces the performance results reported in Table 7 / Fig 8.
- `02_hyperparameter_tuning.py` — 5-fold cross-validated hyperparameter tuning (training data only).
- `03_multiseed_evaluation.py` — multi-seed robustness evaluation across augmentation methods.
- `04_shap_analysis.py` — TreeSHAP feature-importance analysis on the held-out test set (Fig 9-10).
- `05_vif_and_interactions.py` — VIF computation (S1 Table) and pairwise SHAP interaction analysis (S2 Table).

## Requirements
Python 3.10+. Install dependencies with:

```
pip install -r requirements.txt
```

## Data
The third-party AVOID dataset is **not redistributed** here, in accordance with its
terms of use. Access can be requested from the AVOID team at the University of
Central Florida (Prof. Mohamed Abdel-Aty, m.aty@ucf.edu); see the Data Availability
statement of the manuscript.

TabDiff is the open-source diffusion model of Shi et al. (ICLR 2025) and is used
as published, without algorithmic modification:
https://github.com/MinkaiXu/TabDiff

## Expected directory layout
The scripts read data via relative paths from the repository root. After obtaining
the AVOID dataset and generating synthetic samples with TabDiff, arrange files as:

```
.
├── TabDiff/
│   ├── data/avoid/train.csv                          # original training split
│   └── tabdiff/result/avoid/
│       ├── retrain_v1/1800/samples.csv               # TabDiff synthetic samples (main results)
│       └── learnable_schedule/1988/samples.csv       # TabDiff synthetic samples (tuning)
├── smote/data/
│   ├── test.csv                                      # held-out test split (182 samples)
│   └── combined_train.csv                            # SMOTE-augmented training data
├── adasyn/data/combined_train.csv                    # ADASYN-augmented training data
├── CTGAN/balanced_avoid_data.csv                     # CTGAN-augmented training data
└── data/split_data/split_data/test.csv               # test split (used by 02)
```

## Reproducing the main results
```
python 01_main_evaluation.py      # Table 7 / Fig 8 (10 seeds, held-out test set)
python 04_shap_analysis.py        # Fig 9-10 (TreeSHAP)
python 05_vif_and_interactions.py # S1 / S2 Tables
```
Random seeds are fixed in the scripts (seeds 42, 123, 456, 789, 1024, 2048, 3333,
5555, 7777, 9999), so results are deterministic given the same input data.

## License
MIT (see `LICENSE`).
