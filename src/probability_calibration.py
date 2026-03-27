"""
Probability calibration metrics and reliability diagrams for risk models.
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import brier_score_loss, log_loss


def calibration_metrics(y_true, y_proba):
    """
    Return scalar metrics for probabilistic predictions (binary classification).

    Args:
        y_true: array-like of shape (n_samples,)
        y_proba: predicted probability of the positive class

    Returns:
        dict with brier_score_loss and log_loss (natural log)
    """
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba, dtype=float)
    y_proba = np.clip(y_proba, 1e-15, 1.0 - 1e-15)
    return {
        "brier_score_loss": float(brier_score_loss(y_true, y_proba)),
        "log_loss": float(log_loss(y_true, y_proba)),
    }


def plot_calibration_curve(y_true, y_proba, name, save_path):
    """
    Save a single reliability diagram (predicted vs observed frequency).
    """
    fig, ax = plt.subplots(figsize=(7, 6))
    CalibrationDisplay.from_predictions(
        y_true, y_proba, ax=ax, name=name, color="steelblue"
    )
    ax.set_title(f"Kalibrasyon eğrisi — {name}")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_calibration_comparison(y_true, proba_by_name, save_path):
    """
    Overlay multiple calibration curves on one figure.

    Args:
        y_true: ground truth labels
        proba_by_name: dict mapping legend name -> positive-class probabilities
        save_path: output image path
    """
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = plt.cm.tab10(np.linspace(0, 0.9, max(len(proba_by_name), 1)))
    for i, (name, proba) in enumerate(proba_by_name.items()):
        CalibrationDisplay.from_predictions(
            y_true,
            proba,
            ax=ax,
            name=name,
            color=colors[i % len(colors)],
        )
    ax.set_title("Kalibrasyon karşılaştırması (güvenilirlik diyagramları)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
