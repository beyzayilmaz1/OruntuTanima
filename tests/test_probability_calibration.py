import numpy as np
import pytest

from src.probability_calibration import (
    calibration_metrics,
    plot_calibration_curve,
    plot_calibration_comparison,
)


def test_calibration_metrics_range():
    y_true = np.array([0, 1, 0, 1, 1])
    y_proba = np.array([0.1, 0.9, 0.2, 0.7, 0.6])
    m = calibration_metrics(y_true, y_proba)
    assert "brier_score_loss" in m
    assert "log_loss" in m
    assert 0 <= m["brier_score_loss"] <= 1
    assert m["log_loss"] > 0


def test_plot_calibration_curve_writes_file(tmp_path):
    y_true = np.array([0, 1] * 25)
    rng = np.random.default_rng(0)
    y_proba = rng.random(50)
    out = tmp_path / "cal.png"
    plot_calibration_curve(y_true, y_proba, "Test", str(out))
    assert out.is_file()


def test_plot_calibration_comparison_writes_file(tmp_path):
    y_true = np.array([0, 1] * 25)
    rng = np.random.default_rng(1)
    out = tmp_path / "cmp.png"
    plot_calibration_comparison(
        y_true,
        {"A": rng.random(50), "B": rng.random(50)},
        str(out),
    )
    assert out.is_file()
