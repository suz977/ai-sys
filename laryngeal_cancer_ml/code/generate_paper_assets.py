from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split


SEED = 42
LABELS = ["Normal", "Laryngozele", "Vox senilis"]

ROOT = Path(__file__).parent.parent
DOCS = ROOT / "docs"
FIGS = DOCS / "figures"
TABLES = DOCS / "tables"


def prepare_dirs() -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)


def save_class_distribution(y: np.ndarray) -> None:
    counts = np.bincount(y, minlength=len(LABELS))
    total = int(counts.sum())
    pct = (counts / total) * 100.0

    # Save table CSV
    out_csv = TABLES / "class_distribution.csv"
    with out_csv.open("w", encoding="utf-8") as f:
        f.write("class,label_count,percentage\n")
        for i, label in enumerate(LABELS):
            f.write(f"{label},{int(counts[i])},{pct[i]:.2f}\n")

    # Save figure
    plt.figure(figsize=(7, 4))
    bars = plt.bar(LABELS, counts, color=["#4C72B0", "#DD8452", "#55A868"])
    plt.title("Dataset Class Distribution")
    plt.ylabel("Number of Samples")
    plt.xlabel("Class")
    for i, bar in enumerate(bars):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 4,
            f"{int(counts[i])}\n({pct[i]:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    plt.tight_layout()
    plt.savefig(FIGS / "class_distribution.png", dpi=300)
    plt.close()


def main() -> None:
    prepare_dirs()

    # Load arrays
    X = np.load(ROOT / "X_aug.npy")
    y = np.load(ROOT / "y_aug.npy")
    save_class_distribution(y)

    # Recreate training split used in train_cnn.py
    X_train_all, X_test, y_train_all, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_all, y_train_all, test_size=0.20, random_state=SEED, stratify=y_train_all
    )

    # Load normalization and normalize val/test for evaluation
    stats = np.load(ROOT / "models" / "feature_norm_stats.npz")
    mean = stats["mean"]
    std = stats["std"]
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    # Load best model
    model = tf.keras.models.load_model(ROOT / "models" / "voice_cnn_model_best.keras")

    # Predict
    y_val_prob = model.predict(X_val, verbose=0)
    y_test_prob = model.predict(X_test, verbose=0)
    y_val_pred = np.argmax(y_val_prob, axis=1)
    y_test_pred = np.argmax(y_test_prob, axis=1)

    val_acc = accuracy_score(y_val, y_val_pred)
    test_acc = accuracy_score(y_test, y_test_pred)

    # Metrics table
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_test_pred, labels=[0, 1, 2], zero_division=0
    )
    out_metrics = TABLES / "test_metrics_by_class.csv"
    with out_metrics.open("w", encoding="utf-8") as f:
        f.write("class,precision,recall,f1_score,support\n")
        for i, label in enumerate(LABELS):
            f.write(f"{label},{precision[i]:.4f},{recall[i]:.4f},{f1[i]:.4f},{int(support[i])}\n")

    report = classification_report(
        y_test, y_test_pred, target_names=LABELS, digits=4, output_dict=True, zero_division=0
    )
    with (TABLES / "classification_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Save confusion matrix figure
    cm = confusion_matrix(y_test, y_test_pred, labels=[0, 1, 2])
    cm_norm = cm.astype(np.float64) / cm.sum(axis=1, keepdims=True)

    plt.figure(figsize=(6.5, 5.5))
    im = plt.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    plt.title("Normalized Confusion Matrix (Test Set)")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.xticks(range(len(LABELS)), LABELS, rotation=20, ha="right")
    plt.yticks(range(len(LABELS)), LABELS)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            txt = f"{cm[i, j]}\n({cm_norm[i, j]:.2f})"
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            plt.text(j, i, txt, ha="center", va="center", color=color, fontsize=9)

    plt.tight_layout()
    plt.savefig(FIGS / "confusion_matrix_test.png", dpi=300)
    plt.close()

    # Save summary json for direct insertion into paper text
    summary = {
        "seed": SEED,
        "dataset_shape": [int(X.shape[0]), int(X.shape[1]), int(X.shape[2])],
        "train_shape": [int(X_train.shape[0]), int(X_train.shape[1]), int(X_train.shape[2])],
        "val_shape": [int(X_val.shape[0]), int(X_val.shape[1]), int(X_val.shape[2])],
        "test_shape": [int(X_test.shape[0]), int(X_test.shape[1]), int(X_test.shape[2])],
        "val_accuracy": float(val_acc),
        "test_accuracy": float(test_acc),
    }
    with (DOCS / "results_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Model architecture table for the paper
    with (TABLES / "model_architecture.csv").open("w", encoding="utf-8") as f:
        f.write("stage,layer_details\n")
        f.write("Input,MFCC sequence (200 time steps x 40 coefficients)\n")
        f.write("Block 1,Conv1D(64,k=5)+BatchNorm+MaxPool1D(2)+SpatialDropout(0.20)\n")
        f.write("Block 2,Conv1D(128,k=5)+BatchNorm+MaxPool1D(2)+SpatialDropout(0.25)\n")
        f.write("Block 3,Conv1D(256,k=3)+BatchNorm+MaxPool1D(2)+SpatialDropout(0.30)\n")
        f.write("Head,GlobalAveragePooling1D+Dense(128,ReLU,L2=1e-4)+Dropout(0.50)\n")
        f.write("Output,Dense(3,Softmax)\n")

    print("Paper assets generated in docs/")


if __name__ == "__main__":
    main()
