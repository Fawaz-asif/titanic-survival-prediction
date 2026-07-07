"""
Titanic Survival Prediction — Pipeline Training & Deployment
============================================================
Builds a complete sklearn Pipeline with ColumnTransformer preprocessing,
SMOTE balancing, and Logistic Regression for production deployment.

This pipeline can be serialized and used directly for inference
without manual feature preprocessing.

Usage:
    python src/train_pipeline.py
"""

import os
import sys
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feature_engineering import engineer_features


def main():
    """Train and save the deployment pipeline."""
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(project_root, "data", "Titanic-Dataset.csv")
    models_dir = os.path.join(project_root, "models")
    os.makedirs(models_dir, exist_ok=True)

    if not os.path.exists(data_path):
        print(f"Error: Dataset not found at {data_path}")
        sys.exit(1)

    # 1. Load and engineer features
    df = pd.read_csv(data_path)
    df.columns = df.columns.str.strip()

    print(f"Dataset shape: {df.shape}")
    print(f"\nTarget distribution:\n{df['Survived'].value_counts()}\n")

    df = engineer_features(df)

    # 2. Identify column types
    num_cols = df.select_dtypes(include=["int64", "float64"]).columns.drop("Survived")
    cat_cols = df.select_dtypes(include=["object", "category"]).columns

    # 3. Prepare features and target
    X = df.drop("Survived", axis=1)
    y = df["Survived"]

    # Fill missing values before pipeline
    for col in X.columns:
        if X[col].isnull().sum() > 0:
            if X[col].dtype in ["float64", "int64"]:
                X[col] = X[col].fillna(X[col].median())
            else:
                X[col] = X[col].fillna(X[col].mode()[0])

    # 4. Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=43, stratify=y
    )

    # 5. Build preprocessing + model pipeline
    preprocessor = ColumnTransformer(transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols)
    ])

    pipeline = ImbPipeline([
        ("preprocessor", preprocessor),
        ("smote", SMOTE(random_state=42)),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])

    # 6. Hyperparameter tuning
    param_grid = {
        "classifier__C": [1, 10, 100],
        "classifier__solver": ["liblinear", "saga"],
        "classifier__penalty": ["l2"]
    }

    print("Running GridSearchCV...")
    grid = GridSearchCV(pipeline, param_grid, cv=5, scoring="f1", n_jobs=-1, verbose=0)
    grid.fit(X_train, y_train)

    best_pipeline = grid.best_estimator_
    print(f"Best params: {grid.best_params_}")

    # 7. Evaluate on test set
    y_pred = best_pipeline.predict(X_test)

    print("\n" + "=" * 50)
    print("PIPELINE MODEL — TEST SET PERFORMANCE")
    print("=" * 50)
    print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"F1-Score:  {f1_score(y_test, y_pred):.4f}")
    print(f"\nConfusion Matrix:\n{confusion_matrix(y_test, y_pred)}")
    print(f"\nClassification Report:\n{classification_report(y_test, y_pred, target_names=['Did Not Survive', 'Survived'])}")

    # 8. Save pipeline
    joblib.dump(best_pipeline, os.path.join(models_dir, "pipeline_model.pkl"))
    print(f"\n✅ Pipeline saved to models/pipeline_model.pkl")


if __name__ == "__main__":
    main()
