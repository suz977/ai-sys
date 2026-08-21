# Automated Multi-Class Laryngeal Voice Disorder Classification Using MFCC Features and 1D Convolutional Neural Networks

## Abstract
Early screening of laryngeal disorders from voice can support faster referral and intervention. This project presents a three-class voice classification pipeline for **Normal**, **Laryngozele**, and **Vox senilis** categories using Mel-frequency cepstral coefficient (MFCC) features and a 1D convolutional neural network (CNN). The model is trained on 1,372 audio samples represented as fixed-size MFCC tensors (200 x 40). On a held-out 20% test set, the proposed system achieved **89.09% accuracy**, with class-wise F1-scores of **0.8879** (Normal), **0.8994** (Laryngozele), and **0.8862** (Vox senilis). Results indicate that MFCC + 1D CNN is an effective baseline for automated voice-based laryngeal condition classification.

## 1. Introduction
Voice disorders can be an indicator of structural or functional laryngeal abnormalities. Clinical diagnosis remains expert-driven and resource-intensive. Machine learning systems that analyze short voice recordings can provide supportive, low-cost pre-screening tools.

This work focuses on multi-class classification using handcrafted acoustic features (MFCCs) and deep learning. The objective is to classify a voice sample into one of three classes:

1. Normal
2. Laryngozele
3. Vox senilis

## 2. Dataset and Preprocessing

### 2.1 Dataset Summary
The dataset used in this project contains 1,372 preprocessed examples after augmentation.

Table 1. Class distribution (from `docs/tables/class_distribution.csv`)

| Class | Samples | Percentage |
|---|---:|---:|
| Normal | 560 | 40.82% |
| Laryngozele | 420 | 30.61% |
| Vox senilis | 392 | 28.57% |

Figure 1 (`docs/figures/class_distribution.png`) visualizes this distribution.

### 2.2 Feature Extraction
For each audio file:

1. Audio is loaded at 22,050 Hz.
2. Leading/trailing silence is trimmed.
3. MFCCs are extracted with `n_mfcc=40`.
4. Sequence length is fixed to 200 frames via zero-padding or truncation.

The final input tensor shape is `(N, 200, 40)`.

### 2.3 Data Split and Normalization
Using stratified splitting with seed `42`:

1. `80%` train+validation pool, `20%` held-out test set
2. From train+validation pool: `80%` train, `20%` validation

Resulting sizes:

- Train: 877
- Validation: 220
- Test: 275

Feature normalization uses train-only statistics (mean and std) and is applied to validation and test sets.

## 3. Proposed Method

### 3.1 Model Architecture
The classifier is a 1D CNN with batch normalization and dropout-based regularization.

Table 2. Model architecture (from `docs/tables/model_architecture.csv`)

| Stage | Layer Details |
|---|---|
| Input | MFCC sequence (200 time steps x 40 coefficients) |
| Block 1 | Conv1D(64, k=5) + BatchNorm + MaxPool1D(2) + SpatialDropout(0.20) |
| Block 2 | Conv1D(128, k=5) + BatchNorm + MaxPool1D(2) + SpatialDropout(0.25) |
| Block 3 | Conv1D(256, k=3) + BatchNorm + MaxPool1D(2) + SpatialDropout(0.30) |
| Head | GlobalAveragePooling1D + Dense(128, ReLU, L2=1e-4) + Dropout(0.50) |
| Output | Dense(3, Softmax) |

### 3.2 Training Configuration

- Loss: Sparse categorical cross-entropy
- Optimizer: Adam (`lr=1e-3`)
- Batch size: 32
- Epochs: up to 80
- Regularization: spatial dropout + dropout + L2
- Class imbalance handling: computed class weights
- Callbacks: early stopping, learning-rate reduction on plateau, best-model checkpointing

## 4. Experimental Results

### 4.1 Overall Accuracy

- Validation accuracy: **88.18%**
- Test accuracy: **89.09%**

(From `docs/results_summary.json`)

### 4.2 Per-Class Metrics
Table 3. Test-set precision, recall, and F1-score (from `docs/tables/test_metrics_by_class.csv`)

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Normal | 0.9314 | 0.8482 | 0.8879 | 112 |
| Laryngozele | 0.8941 | 0.9048 | 0.8994 | 84 |
| Vox senilis | 0.8409 | 0.9367 | 0.8862 | 79 |

### 4.3 Confusion Matrix
Figure 2 (`docs/figures/confusion_matrix_test.png`) shows the normalized confusion matrix. The strongest recall is observed for **Vox senilis** (0.9367), while **Normal** has relatively lower recall (0.8482), suggesting overlap between Normal and pathological voice patterns in some cases.

## 5. Discussion
The MFCC + 1D CNN pipeline demonstrates strong multi-class performance for this dataset. The model reaches near-90% test accuracy with moderate complexity and no recurrent layers, indicating that local temporal patterns in MFCC sequences are highly informative.

Observed limitations:

1. Class-specific bias remains (Normal recall lower than other classes).
2. Performance is reported on a single split; cross-validation is not yet included.
3. The dataset includes class-targeted augmentation, which may influence class-wise behavior.

## 6. Conclusion
This project shows that MFCC-based 1D CNN classification is an effective approach for automated laryngeal voice disorder screening across three classes. The final model achieved **89.09%** test accuracy and balanced F1-scores around 0.89 across classes. Future work should include patient-level splitting, cross-validation, and calibration/uncertainty analysis for clinical deployment readiness.

## 7. Reproducibility
Main scripts used:

1. Training: `code/train_cnn.py`
2. Inference on new voice sample: `code/predict_voice.py`
3. Paper figures/tables generation: `code/generate_paper_assets.py`

Run assets generation:

```powershell
.\venv\Scripts\python.exe code/generate_paper_assets.py
```

This command refreshes:

1. `docs/figures/class_distribution.png`
2. `docs/figures/confusion_matrix_test.png`
3. `docs/tables/class_distribution.csv`
4. `docs/tables/test_metrics_by_class.csv`
5. `docs/tables/model_architecture.csv`
6. `docs/results_summary.json`
