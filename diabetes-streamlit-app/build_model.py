"""
Train and save clinical_diabetes_pipeline.pkl + feature_names.pkl for the Streamlit app.
Matches the notebook deployment pipeline (imputer -> scaler -> RandomForest).
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(ROOT, "..", "data", "diabetes.csv"))


def main():
    if not os.path.isfile(DATA):
        print(f"Dataset not found: {DATA}", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(DATA)
    zero_features = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    df[zero_features] = df[zero_features].replace(0, np.nan)
    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]

    clinical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    class_weight="balanced",
                    n_estimators=200,
                    max_depth=10,
                    random_state=42,
                ),
            ),
        ]
    )
    clinical_pipeline.fit(X, y)

    joblib.dump(clinical_pipeline, os.path.join(ROOT, "clinical_diabetes_pipeline.pkl"))
    joblib.dump(list(X.columns), os.path.join(ROOT, "feature_names.pkl"))
    print(f"Saved pipeline and feature names to {ROOT}")


if __name__ == "__main__":
    main()
