import argparse
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier
from .preprocess import load_and_clean


def _base_estimator(model_type, y_train):
    if model_type == 'random_forest':
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )
    if model_type == 'xgboost':
        return XGBClassifier(
            n_estimators=150,
            max_depth=6,
            learning_rate=0.1,
            scale_pos_weight=sum(y_train == 0) / sum(y_train == 1),
            eval_metric='logloss',
            random_state=42,
        )
    if model_type == 'logistic_regression':
        return LogisticRegression(
            class_weight='balanced',
            max_iter=2000,
            random_state=42,
        )
    raise ValueError(
        "Invalid model_type. Choose 'random_forest', 'xgboost', or 'logistic_regression'"
    )


def train_model(data_path, model_type='random_forest', save_path='models/', calibrate_method=None):
    """
    Train and save diabetes prediction model
    
    Args:
        data_path (str): Path to diabetes.csv
        model_type (str): 'random_forest', 'xgboost', or 'logistic_regression'
        save_path (str): Directory to save model
        calibrate_method (str|None): If set, 'sigmoid' (Platt) or 'isotonic' for CalibratedClassifierCV
    """
    # Load and preprocess data
    X_train, X_test, y_train, y_test, feature_names = load_and_clean(data_path)
    
    base = _base_estimator(model_type, y_train)
    if calibrate_method:
        model = CalibratedClassifierCV(base, method=calibrate_method, cv=5)
    else:
        model = base
    
    # Train model
    model.fit(X_train, y_train)
    
    # Save model
    cal_suffix = f"_cal_{calibrate_method}" if calibrate_method else ""
    out_name = f"diabetes_{model_type}{cal_suffix}.pkl"
    joblib.dump(model, f"{save_path}/{out_name}")
    print(f"Model eğitildi ve kaydedildi: {save_path}/{out_name}")
    
    # Return test set for evaluation
    return model, X_test, y_test

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Diyabet tahmin modeli eğitimi')
    parser.add_argument('--data', type=str, default='data/diabetes.csv',
                        help='diabetes.csv dosya yolu')
    parser.add_argument('--model', type=str, default='random_forest',
                        choices=['random_forest', 'xgboost', 'logistic_regression'],
                        help='Eğitilecek model türü')
    parser.add_argument('--output', type=str, default='models/',
                        help='Modelin kaydedileceği klasör')
    parser.add_argument('--calibrate', type=str, default=None,
                        choices=['sigmoid', 'isotonic'],
                        help='İsteğe bağlı: olasılık kalibrasyonu (sigmoid/isotonic); verilmezse kalibrasyonsuz')
    
    args = parser.parse_args()
    
    train_model(
        data_path=args.data,
        model_type=args.model,
        save_path=args.output,
        calibrate_method=args.calibrate,
    )