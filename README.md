# Multi-Lead Shared-Weight CNN for Myocardial Infarction Detection

A TensorFlow/Keras research pipeline for binary classification of ECG recordings into:

- **Myocardial infarction**
- **Healthy control**

The implementation uses three ECG leads (**II, V2, and V5**), heartbeat-centered continuous wavelet transform (CWT) scalograms, and a multi-branch 2D CNN whose lead-specific branches share the same encoder weights.

> **Research-use disclaimer:** This repository is intended for methodological research and reproducibility. It is not a medical device and must not be used for clinical diagnosis or treatment decisions.

## Overview

The pipeline performs the following operations:

1. Reads records from the **PTB Diagnostic ECG Database**.
2. Retains leads II, V2, and V5.
3. Removes baseline drift with a 200 ms moving-average estimate.
4. Applies a zero-phase third-order Butterworth low-pass filter at 50 Hz.
5. Detects QRS events from a multichannel first-difference representation using a one-component truncated SVD and adaptive peak detection.
6. Extracts 800 ms heartbeat windows centered on detected peaks (`±400 ms`, at 1 kHz).
7. Computes 128-scale Morlet CWT maps for each selected lead.
8. Optionally derives local 2D SVD-entropy maps from the CWT scalograms using the included `ENTRMAP.py` module.
9. Applies magnitude, `log1p` dynamic-range compression, and global Z-score normalization.
10. Trains a shared-weight multi-branch 2D CNN.
11. Evaluates the model with five-fold grouped cross-validation and aggregates segment probabilities at the recording level.

## Model architecture

Each lead is processed by the same convolutional encoder:

- Conv2D(32) + BatchNorm + ReLU + MaxPool
- Conv2D(64) + BatchNorm + ReLU + MaxPool
- Conv2D(128) + BatchNorm + ReLU
- GlobalAveragePooling2D

The three encoded feature vectors are concatenated and passed to a dense classifier:

- Dense(128) + ReLU + Dropout(0.4)
- Dense(32) + ReLU
- Dense(2) + Softmax

This architecture is **Siamese-style in the sense of shared encoder weights**, but it is not a classical contrastive or triplet-loss Siamese network.

## Input representation

For each heartbeat and each lead, the model receives a tensor of shape:

```text
128 × 800 × 1
```

where:

- `128` is the number of CWT scales;
- `800` is the 800 ms heartbeat window sampled at 1 kHz;
- `1` is the single-lead image channel.

The complete model receives three such tensors, one for each selected lead.

## Repository structure

```text
ptb-ecg-shared-cnn/
├── main_pipeline.py
├── ENTRMAP.py
├── requirements.txt
├── README.md
├── LICENSE
├── CITATION.cff
└── .gitignore
```

The `ENTRMAP.py` module is included in the repository and is used for generating local entropy-map representations from CWT scalograms.

## Dataset

Download the official **PTB Diagnostic ECG Database v1.0.0** from PhysioNet:

- https://physionet.org/content/ptbdb/1.0.0/

Expected local directory:

```text
ptb-diagnostic-ecg-database-1.0.0/
```

The dataset is distributed separately under the **Open Data Commons Attribution License v1.0**. Do not commit the dataset, generated binary caches, or trained model files to this repository.

## Installation

Python 3.10 or 3.11 is recommended for a reproducible TensorFlow environment.

### Windows PowerShell

```powershell
git clone https://github.com/velichko-andrei/ptb-ecg-shared-cnn.git
cd ptb-ecg-shared-cnn

py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Linux or macOS

```bash
git clone https://github.com/velichko-andrei/ptb-ecg-shared-cnn.git
cd ptb-ecg-shared-cnn

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Required local files

The repository includes the source files required by the pipeline, including `ENTRMAP.py`.

The script currently starts in precomputed-cache mode and expects the following local cache file in the repository root:

```text
SVD_matrix_1_6_10.pkl
```

The cache file is not included in the repository because it can be large and is generated from the PTB records.

### Option A — use an existing cache

Place the following file in the repository root:

```text
SVD_matrix_1_6_10.pkl
```

Then run:

```bash
python main_pipeline.py
```

### Option B — regenerate the cache from PhysioNet records

1. Download and unpack the PTB dataset.
2. In `main_pipeline.py`, change the cache-selection condition from:

```python
if (1):
```

to:

```python
if (0):
```

3. Run:

```bash
python main_pipeline.py
```

The regenerated cache should remain local and should not be committed to the repository.

## Mixed-precision acceleration

The script enables TensorFlow mixed precision:

```python
from tensorflow.keras import mixed_precision

policy = mixed_precision.Policy("mixed_float16")
mixed_precision.set_global_policy(policy)
```

This can reduce GPU memory usage and accelerate training on compatible NVIDIA GPUs. Actual speedup depends on the GPU, TensorFlow build, CUDA/cuDNN configuration, batch size, and input pipeline.

## Output files

Each run creates a timestamped results directory containing files such as:

```text
ECG_Research/
└── Research_YYYYMMDD_HHMM/
    ├── BEST_MODEL_overall.h5
    ├── final_patient_metrics.csv
    ├── learning_histories.json
    └── final_plots.png
```

## Important validation notes

The uploaded implementation should be described carefully in publications and repository documentation:

1. **Grouping is currently recording-level, not patient-level.**  
   In `group_segment`, the group identifier is the record index (`groups.append(i)`). Multiple records belonging to the same PTB patient can therefore appear in different folds unless the code is changed to use the actual patient identifier.

2. **The current “patient-level” aggregation is technically recording-level aggregation.**  
   The code averages all heartbeat predictions belonging to one group, and each group currently represents one recording.

3. **Global normalization is calculated before cross-validation.**  
   Mean and standard deviation are computed from the complete feature tensor before fold splitting. For strict evaluation, calculate normalization statistics only on each training fold and apply them to that fold's validation/test data.

4. **The held-out fold is used both for early stopping and final evaluation.**  
   A stricter experimental design should use nested validation or a train/validation/test split within each outer fold.

5. **Class weights are fixed, not automatically estimated.**  
   The current configuration is:

```python
class_weight = {0: 1.0, 1: 2.0}
```

6. **No state-of-the-art claim is included here.**  
   Add such a claim only after reporting a reproducible comparison against clearly specified baselines under the same data split.

These points do not prevent the repository from being useful, but they should be corrected before presenting the results as strict patient-independent clinical validation.

## Reproducibility recommendations

For a publication-ready release, consider adding:

- exact patient and record counts after class filtering;
- deterministic random seeds;
- patient identifiers for `GroupKFold`;
- fold-specific normalization;
- a separate validation subset for early stopping;
- environment versions generated with `pip freeze`;
- fold assignments saved to CSV;
- confusion matrices, ROC-AUC, PR-AUC, sensitivity, and specificity;
- model checkpoints in the modern `.keras` format;
- unit tests for preprocessing and heartbeat extraction.

## Citation

Use the metadata in `CITATION.cff` or cite the associated article when it becomes available.

## License

The source code is released under the MIT License. The PTB dataset is not covered by the MIT License and remains subject to its original PhysioNet data license.
