"""
Titanic Survival Prediction — Flask Web Application
=====================================================
A web interface for predicting Titanic passenger survival
using the trained pipeline model.

Usage:
    python app/app.py
"""

import os
import sys
from flask import Flask, render_template, request
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

# Resolve paths relative to app directory
APP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(APP_DIR)
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

# Add src to path for imports
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
from feature_engineering import get_age_bin

# Load pipeline
try:
    pipeline = joblib.load(os.path.join(MODELS_DIR, "pipeline_model.pkl"))
    print("✅ Pipeline model loaded successfully!")
except FileNotFoundError:
    print("❌ Pipeline model not found. Run 'python src/train_pipeline.py' first.")
    sys.exit(1)

# Valid options
VALID_SEX = ["male", "female"]
VALID_EMBARKED = ["C", "Q", "S"]
VALID_TITLES = ["Mr", "Mrs", "Miss", "Master", "Officer", "Noble", "None"]


def validate_input(value, valid_options=None, input_type=str):
    """Validate a single form input value."""
    try:
        if input_type == int:
            value = int(value)
        elif input_type == float:
            value = float(value)
        else:
            value = str(value).strip()

        if valid_options:
            if str(value).lower() not in [v.lower() for v in valid_options]:
                return None
        return value
    except (ValueError, TypeError):
        return None


@app.route("/", methods=["GET", "POST"])
def index():
    """Handle both the form display and prediction."""
    prediction = ""
    probs = None
    error_msg = ""

    if request.method == "POST":
        # Validate all inputs
        pclass = validate_input(request.form.get("pclass"), input_type=int)
        sex = validate_input(request.form.get("sex"), VALID_SEX)
        age = validate_input(request.form.get("age"), input_type=float)
        sibsp = validate_input(request.form.get("sibsp"), input_type=int)
        parch = validate_input(request.form.get("parch"), input_type=int)
        fare = validate_input(request.form.get("fare"), input_type=float)
        embarked = validate_input(request.form.get("embarked"), VALID_EMBARKED)
        title = validate_input(request.form.get("title"), VALID_TITLES)

        if None in [pclass, sex, age, sibsp, parch, fare, embarked, title]:
            error_msg = "Invalid input. Please check your entries."
        else:
            try:
                # Compute engineered features
                family_size = sibsp + parch + 1
                is_alone = 1 if family_size == 1 else 0
                fare_log = np.log(fare + 1)
                sex_pclass = f"{sex}_{pclass}"
                cabin_known = 0
                age_bin = get_age_bin(age)

                user_data = {
                    "Pclass": pclass,
                    "Sex": sex,
                    "Age": age,
                    "SibSp": sibsp,
                    "Parch": parch,
                    "Fare": fare,
                    "Embarked": embarked,
                    "Title": title,
                    "FamilySize": family_size,
                    "IsAlone": is_alone,
                    "CabinKnown": cabin_known,
                    "AgeBin": age_bin,
                    "FareLog": fare_log,
                    "Sex_Pclass": sex_pclass,
                }

                input_df = pd.DataFrame([user_data])
                probs = pipeline.predict_proba(input_df)[0]
                pred_class = pipeline.predict(input_df)[0]
                prediction = "Survived" if pred_class == 1 else "Did not survive"

            except Exception as e:
                error_msg = f"Error during prediction: {e}"

    return render_template(
        "index.html",
        prediction=prediction,
        probs=probs,
        error_msg=error_msg
    )


if __name__ == "__main__":
    app.run(debug=True, port=5001)
