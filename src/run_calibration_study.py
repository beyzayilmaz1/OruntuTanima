"""
Olasılık kalibrasyonu karşılaştırması: kalibrasyonsuz RF, isotonic RF, lojistik regresyon.

Proje kökünden:
    python -m src.run_calibration_study

Çıktı: reports/figures/calibration_comparison_study.png ve Brier / log-loss değerleri.
"""
from pathlib import Path

from sklearn.calibration import CalibratedClassifierCV

from .preprocess import load_and_clean
from .probability_calibration import calibration_metrics, plot_calibration_comparison
from .train import _base_estimator


def main():
    root = Path(__file__).resolve().parent.parent
    data_path = root / "data" / "diabetes.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Veri seti bulunamadı: {data_path}")

    X_train, X_test, y_train, y_test, _ = load_and_clean(str(data_path))

    rf = _base_estimator("random_forest", y_train)
    rf.fit(X_train, y_train)
    proba_uncal = rf.predict_proba(X_test)[:, 1]

    rf_cal = CalibratedClassifierCV(
        _base_estimator("random_forest", y_train), method="isotonic", cv=5
    )
    rf_cal.fit(X_train, y_train)
    proba_cal = rf_cal.predict_proba(X_test)[:, 1]

    lr = _base_estimator("logistic_regression", y_train)
    lr.fit(X_train, y_train)
    proba_lr = lr.predict_proba(X_test)[:, 1]

    curves = {
        "RF uncalibrated": proba_uncal,
        "RF + isotonic": proba_cal,
        "Logistic regression": proba_lr,
    }

    print("Kalibrasyon metrikleri (ayrılmış test kümesi):")
    for name, p in curves.items():
        m = calibration_metrics(y_test, p)
        print(
            f"  {name}: Brier={m['brier_score_loss']:.4f}, "
            f"log_loss={m['log_loss']:.4f}"
        )

    out_dir = root / "reports" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "calibration_comparison_study.png"
    plot_calibration_comparison(y_test, curves, str(out_path))
    print(f"Kalibrasyon grafiği kaydedildi: {out_path}")


if __name__ == "__main__":
    main()
