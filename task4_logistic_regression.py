"""Task 4: Binary Classification with Logistic Regression (Breast Cancer Wisconsin)."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "data.csv"
OUTPUT_DIR = BASE_DIR / "outputs"


def load_and_prepare(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load Breast Cancer Wisconsin dataset, clean columns, and encode target."""
    df = pd.read_csv(path)
    print("=" * 65)
    print("STEP 1: LOAD & PREPARE DATASET")
    print("=" * 65)
    print(f"Raw shape: {df.shape[0]} rows x {df.shape[1]} columns")

    drop_cols = [c for c in ["id", "Unnamed: 32"] if c in df.columns]
    df = df.drop(columns=drop_cols)
    df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})

    print(f"Dropped columns: {drop_cols}")
    print(f"Remaining missing values: {df.isnull().sum().sum()}")
    counts = df["diagnosis"].value_counts()
    print(f"Class distribution -> Benign (0): {counts[0]} ({counts[0]/len(df)*100:.1f}%), "
          f"Malignant (1): {counts[1]} ({counts[1]/len(df)*100:.1f}%)")

    X = df.drop(columns=["diagnosis"])
    y = df["diagnosis"]
    return X, y


def evaluate_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, float]:
    """Compute classification metrics at a given probability threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def plot_confusion_and_roc(
    cm: np.ndarray,
    fpr: np.ndarray,
    tpr: np.ndarray,
    roc_auc: float,
    output_dir: Path,
) -> None:
    """Plot confusion matrix heatmap and ROC curve side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Confusion Matrix
    im = axes[0].imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)
    labels = ["Benign (0)", "Malignant (1)"]
    axes[0].set_xticks([0, 1])
    axes[0].set_yticks([0, 1])
    axes[0].set_xticklabels(labels)
    axes[0].set_yticklabels(labels)
    axes[0].set_xlabel("Predicted Label")
    axes[0].set_ylabel("True Label")
    axes[0].set_title("Confusion Matrix (Threshold = 0.50)", fontweight="bold")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            axes[0].text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=14, fontweight="bold",
            )

    # ROC Curve
    axes[1].plot(fpr, tpr, color="#D62728", linewidth=2.2, label=f"Logistic Regression (AUC = {roc_auc:.4f})")
    axes[1].plot([0, 1], [0, 1], color="navy", linestyle="--", linewidth=1.2, label="Random Classifier")
    axes[1].set_xlim([-0.02, 1.02])
    axes[1].set_ylim([-0.02, 1.02])
    axes[1].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[1].set_ylabel("True Positive Rate (Recall / Sensitivity)")
    axes[1].set_title("ROC Curve", fontweight="bold")
    axes[1].legend(loc="lower right")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(output_dir / "01_confusion_matrix_and_roc.png", dpi=150)
    plt.close()


def plot_threshold_tuning(tuning_df: pd.DataFrame, best_thresh: float, output_dir: Path) -> None:
    """Plot precision, recall, F1, and accuracy across decision thresholds."""
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(tuning_df["threshold"], tuning_df["precision"], marker="o", label="Precision", linewidth=2)
    ax.plot(tuning_df["threshold"], tuning_df["recall"], marker="s", label="Recall", linewidth=2)
    ax.plot(tuning_df["threshold"], tuning_df["f1"], marker="^", label="F1-Score", linewidth=2)
    ax.plot(tuning_df["threshold"], tuning_df["accuracy"], linestyle="--", label="Accuracy", alpha=0.8)
    ax.axvline(0.5, color="gray", linestyle=":", linewidth=1.4, label="Default (0.50)")
    ax.axvline(best_thresh, color="#D62728", linestyle="-.", linewidth=1.6, label=f"Best F1 ({best_thresh:.2f})")
    ax.set_title("Decision Threshold Tuning: Precision vs Recall Trade-off", fontsize=13, fontweight="bold")
    ax.set_xlabel("Classification Threshold")
    ax.set_ylabel("Score")
    ax.set_ylim([0.75, 1.02])
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(output_dir / "02_threshold_tuning.png", dpi=150)
    plt.close()


def plot_sigmoid_curve(
    z_scores: np.ndarray,
    y_prob: np.ndarray,
    y_test: pd.Series,
    best_thresh: float,
    output_dir: Path,
) -> None:
    """Plot the sigmoid function overlaid with test-set log-odds z and predicted probabilities."""
    z_grid = np.linspace(-10, 10, 400)
    sigmoid_grid = 1.0 / (1.0 + np.exp(-z_grid))

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.plot(z_grid, sigmoid_grid, color="black", linewidth=2.2, label=r"Sigmoid $\sigma(z) = \frac{1}{1 + e^{-z}}$")

    z_clipped = np.clip(z_scores, -9.8, 9.8)
    benign_mask = (y_test.to_numpy() == 0)
    malignant_mask = (y_test.to_numpy() == 1)

    ax.scatter(z_clipped[benign_mask], y_prob[benign_mask], color="#3274A1", alpha=0.75, s=40, label="Test: Benign (0)")
    ax.scatter(z_clipped[malignant_mask], y_prob[malignant_mask], color="#D62728", alpha=0.75, s=40, label="Test: Malignant (1)")
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1.4, label="Default Threshold = 0.50 (z = 0)")
    ax.axhline(best_thresh, color="#2CA02C", linestyle="--", linewidth=1.4, label=f"Tuned Threshold = {best_thresh:.2f}")

    ax.set_title("Logistic Regression Sigmoid Function & Test-Set Predictions", fontsize=13, fontweight="bold")
    ax.set_xlabel("Linear Predictor (Log-Odds z = w^T x + b, clipped to [-10, 10] for display)")
    ax.set_ylabel("Predicted Probability P(Malignant | x)")
    ax.legend(loc="center right")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(output_dir / "03_sigmoid_curve.png", dpi=150)
    plt.close()


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    X, y = load_and_prepare(DATA_PATH)

    print("\n" + "=" * 65)
    print("STEP 2 & 3: TRAIN/TEST SPLIT, STANDARDIZATION & LOGISTIC REGRESSION")
    print("=" * 65)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print(f"Train size: {len(X_train)} | Test size: {len(X_test)} (stratified)")

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train_scaled, y_train)

    y_prob = clf.predict_proba(X_test_scaled)[:, 1]
    y_pred_default = (y_prob >= 0.5).astype(int)
    z_scores = clf.decision_function(X_test_scaled)

    print("\n" + "=" * 65)
    print("STEP 4: EVALUATION (DEFAULT THRESHOLD = 0.50)")
    print("=" * 65)
    cm = confusion_matrix(y_test, y_pred_default)
    roc_auc = roc_auc_score(y_test, y_prob)
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    print("Confusion Matrix:\n", cm)
    print(f"Accuracy : {accuracy_score(y_test, y_pred_default):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred_default):.4f}")
    print(f"Recall   : {recall_score(y_test, y_pred_default):.4f}")
    print(f"F1-Score : {f1_score(y_test, y_pred_default):.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_default, target_names=["Benign (0)", "Malignant (1)"]))

    plot_confusion_and_roc(cm, fpr, tpr, roc_auc, OUTPUT_DIR)

    print("=" * 65)
    print("STEP 5: THRESHOLD TUNING & SIGMOID CURVE")
    print("=" * 65)
    thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)
    tuning_rows = [evaluate_at_threshold(y_test.to_numpy(), y_prob, float(t)) for t in thresholds]
    tuning_df = pd.DataFrame(tuning_rows)
    tuning_df.to_csv(OUTPUT_DIR / "threshold_tuning.csv", index=False)

    best_row = tuning_df.loc[tuning_df["f1"].idxmax()]
    best_thresh = float(best_row["threshold"])
    print(tuning_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nBest F1 threshold: {best_thresh:.2f} -> Precision={best_row['precision']:.4f}, "
          f"Recall={best_row['recall']:.4f}, F1={best_row['f1']:.4f}, Accuracy={best_row['accuracy']:.4f}")

    plot_threshold_tuning(tuning_df, best_thresh, OUTPUT_DIR)
    plot_sigmoid_curve(z_scores, y_prob, y_test, best_thresh, OUTPUT_DIR)
    print(f"\nSaved all Task 4 outputs to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
