"""
Titanic Survival Prediction — Multi-Model Comparison
=====================================================
Trains and compares 4 ML models on the Titanic dataset with custom
feature engineering, SMOTE class balancing, and GridSearchCV tuning.

Usage:
    python src/train.py
"""

import os
import sys
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score, precision_score, recall_score
)
from imblearn.over_sampling import SMOTE

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feature_engineering import engineer_features


def load_and_preprocess(filepath: str) -> tuple:
    """Load dataset, apply feature engineering, handle missing values.

    Args:
        filepath: Path to the Titanic-Dataset.csv file.

    Returns:
        Tuple of (X, y) — features DataFrame and target Series.
    """
    df = pd.read_csv(filepath)
    df.columns = df.columns.str.strip()

    print(f"Dataset shape: {df.shape}")
    print(f"\nTarget distribution:\n{df['Survived'].value_counts()}\n")

    # Apply feature engineering
    df = engineer_features(df)

    # Handle missing values
    num_cols = df.select_dtypes(include=["int64", "float64"]).columns.drop("Survived")
    cat_cols = df.select_dtypes(include=["object", "category"]).columns

    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())
    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    # One-hot encode categorical features
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    # Ensure all boolean columns are numeric
    bool_cols = df.select_dtypes(include=["bool"]).columns
    df[bool_cols] = df[bool_cols].astype(int)

    X = df.drop("Survived", axis=1)
    y = df["Survived"]

    return X, y


def train_models(X_train, y_train):
    """Train 4 ML models with hyperparameter tuning."""
    models = {}

    # --- Logistic Regression ---
    print("Training Logistic Regression...")
    lr_grid = GridSearchCV(
        LogisticRegression(max_iter=1000),
        param_grid={
            "penalty": ["l2"],
            "C": [1, 10, 100],
            "solver": ["liblinear", "saga"],
            "class_weight": ["balanced"]
        },
        cv=5, scoring="f1", n_jobs=-1, verbose=0
    )
    lr_grid.fit(X_train, y_train)
    models["Logistic Regression"] = lr_grid.best_estimator_
    print(f"  Best params: {lr_grid.best_params_}")

    # --- SVM ---
    print("Training SVM...")
    svm_grid = GridSearchCV(
        SVC(),
        param_grid={
            "C": [0.1, 1, 10],
            "kernel": ["linear", "rbf", "poly"],
            "gamma": ["scale", "auto"],
            "class_weight": ["balanced"]
        },
        cv=5, scoring="f1", n_jobs=-1, verbose=0
    )
    svm_grid.fit(X_train, y_train)
    models["SVM"] = svm_grid.best_estimator_
    print(f"  Best params: {svm_grid.best_params_}")

    # --- Decision Tree ---
    print("Training Decision Tree...")
    dt_model = DecisionTreeClassifier(
        class_weight="balanced", max_depth=5, random_state=42
    )
    dt_model.fit(X_train, y_train)
    models["Decision Tree"] = dt_model

    # --- Random Forest ---
    print("Training Random Forest...")
    rf_grid = GridSearchCV(
        RandomForestClassifier(random_state=42),
        param_grid={
            "n_estimators": [100, 200, 300],
            "max_depth": [None, 5, 10],
            "min_samples_split": [2, 5, 10],
            "class_weight": ["balanced"]
        },
        cv=5, scoring="f1", n_jobs=-1, verbose=0
    )
    rf_grid.fit(X_train, y_train)
    models["Random Forest"] = rf_grid.best_estimator_
    print(f"  Best params: {rf_grid.best_params_}")

    return models


def evaluate_models(models: dict, X_test, y_test) -> pd.DataFrame:
    """Evaluate all models and print comparison table."""
    results = []

    print("\n" + "=" * 65)
    print("MODEL COMPARISON")
    print("=" * 65)
    print(f"{'Model':<22}{'Accuracy':<12}{'F1-Score':<12}{'Recall':<12}{'Precision':<12}")
    print("-" * 65)

    for name, model in models.items():
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)

        print(f"{name:<22}{acc:<12.4f}{f1:<12.4f}{rec:<12.4f}{prec:<12.4f}")
        results.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "F1-Score": round(f1, 4),
            "Recall": round(rec, 4),
            "Precision": round(prec, 4)
        })

    print("=" * 65)

    for name, model in models.items():
        y_pred = model.predict(X_test)
        print(f"\n{name} — Classification Report:")
        print(classification_report(y_test, y_pred, target_names=["Did Not Survive", "Survived"]))

    return pd.DataFrame(results)


def main():
    """Main training pipeline."""
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(project_root, "data", "Titanic-Dataset.csv")
    models_dir = os.path.join(project_root, "models")

    os.makedirs(models_dir, exist_ok=True)

    if not os.path.exists(data_path):
        print(f"Error: Dataset not found at {data_path}")
        sys.exit(1)

    # 1. Load and preprocess
    X, y = load_and_preprocess(data_path)

    # 2. Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=43, stratify=y
    )

    # 3. Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 4. SMOTE
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)
    print(f"After SMOTE — Training samples: {len(X_train_res)}")

    # 5. Train models
    models = train_models(X_train_res, y_train_res)

    # 6. Evaluate
    metrics_df = evaluate_models(models, X_test_scaled, y_test)

    # 7. Save best model and scaler
    best_model_name = metrics_df.loc[metrics_df["F1-Score"].idxmax(), "Model"]
    best_model = models[best_model_name]

    joblib.dump(best_model, os.path.join(models_dir, "best_model.pkl"))
    joblib.dump(scaler, os.path.join(models_dir, "scaler.pkl"))
    joblib.dump(X.columns.tolist(), os.path.join(models_dir, "feature_names.pkl"))

    print(f"\n✅ Best model ({best_model_name}) saved to models/best_model.pkl")
    print(f"✅ Scaler saved to models/scaler.pkl")


if __name__ == "__main__":
    main()
