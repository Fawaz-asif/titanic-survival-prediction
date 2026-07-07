"""
Titanic Survival Prediction — CLI Inference Tool
=================================================
Loads the trained pipeline and predicts survival for
user-provided passenger details.

Usage:
    python src/predict.py
"""

import os
import sys
import pandas as pd
import numpy as np
import joblib

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feature_engineering import get_age_bin


def load_pipeline():
    """Load the trained pipeline model."""
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(project_root, "models")
    pipeline_path = os.path.join(models_dir, "pipeline_model.pkl")

    try:
        pipeline = joblib.load(pipeline_path)
        return pipeline
    except FileNotFoundError:
        print("❌ Pipeline model not found. Please run train_pipeline.py first.")
        print("   Usage: python src/train_pipeline.py")
        sys.exit(1)


# Valid options for categorical inputs
VALID_SEX = ["male", "female"]
VALID_EMBARKED = ["C", "Q", "S"]
VALID_TITLES = ["Mr", "Mrs", "Miss", "Master", "Officer", "Noble", "None"]


def get_validated_input(prompt: str, valid_options=None, input_type=str):
    """Get and validate user input."""
    while True:
        try:
            value = input(prompt).strip()
            if input_type == int:
                value = int(value)
            elif input_type == float:
                value = float(value)

            if valid_options:
                if str(value).lower() in [v.lower() for v in valid_options]:
                    return value if input_type != str else str(value)
                else:
                    print(f"  Invalid. Options: {valid_options}")
            else:
                return value
        except ValueError:
            print(f"  Please enter a valid {input_type.__name__}.")


def get_user_input():
    """Collect passenger details from user."""
    print("\n🚢 Titanic Survival Prediction")
    print("=" * 45)
    print("Enter passenger details:\n")

    pclass = get_validated_input("  Passenger Class (1/2/3): ", input_type=int)
    sex = get_validated_input("  Sex (male/female): ", VALID_SEX).lower()
    age = get_validated_input("  Age: ", input_type=float)
    sibsp = get_validated_input("  Siblings/Spouses aboard: ", input_type=int)
    parch = get_validated_input("  Parents/Children aboard: ", input_type=int)
    fare = get_validated_input("  Fare: ", input_type=float)
    embarked = get_validated_input("  Port (C/Q/S): ", VALID_EMBARKED).upper()
    title = get_validated_input("  Title (Mr/Mrs/Miss/Master/Officer/Noble): ", VALID_TITLES)

    # Compute engineered features
    family_size = sibsp + parch + 1
    is_alone = 1 if family_size == 1 else 0
    fare_log = np.log(fare + 1)
    sex_pclass = f"{sex}_{pclass}"
    cabin_known = 0  # Assume unknown for user input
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

    return pd.DataFrame([user_data])


def main():
    """Main prediction loop."""
    pipeline = load_pipeline()

    while True:
        input_df = get_user_input()

        try:
            probs = pipeline.predict_proba(input_df)[0]
            pred_class = pipeline.predict(input_df)[0]

            print(f"\n{'=' * 45}")
            print(f"🚢 Prediction: {'Survived ✅' if pred_class == 1 else 'Did Not Survive ❌'}")
            print(f"   Survival Probability:  {probs[1]:.2%}")
            print(f"   Death Probability:     {probs[0]:.2%}")
            print(f"{'=' * 45}\n")
        except Exception as e:
            print(f"\n❌ Prediction error: {e}\n")

        cont = input("Enter another passenger? (y/n): ").strip().lower()
        if cont != "y":
            print("Goodbye!")
            break


if __name__ == "__main__":
    main()
