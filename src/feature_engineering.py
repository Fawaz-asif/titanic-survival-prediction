"""
Feature Engineering Utilities for Titanic Dataset
===================================================
Provides reusable feature engineering functions used in both
training and inference pipelines.
"""

import pandas as pd
import numpy as np


def extract_title(name: str) -> str:
    """Extract and normalize title from passenger name.

    Args:
        name: Full passenger name (e.g., "Braund, Mr. Owen Harris").

    Returns:
        Normalized title string.
    """
    if pd.isnull(name):
        return "None"
    title = name.split(",")[1].split(".")[0].strip()

    # Normalize rare titles
    title_map = {
        "Mlle": "Miss", "Ms": "Miss",
        "Mme": "Mrs",
        "Capt": "Officer", "Col": "Officer", "Major": "Officer",
        "Dr": "Officer", "Rev": "Officer",
        "Countess": "Noble", "Lady": "Noble", "Sir": "Noble",
        "Jonkheer": "Noble", "Don": "Noble", "Dona": "Noble"
    }
    return title_map.get(title, title)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply feature engineering to the Titanic dataset.

    Creates the following new features:
    - Title: Extracted from passenger name
    - FamilySize: SibSp + Parch + 1
    - IsAlone: 1 if traveling alone
    - CabinKnown: 1 if cabin number is available
    - AgeBin: Age group category
    - FareLog: Log-transformed fare
    - Sex_Pclass: Interaction feature

    Args:
        df: Raw Titanic DataFrame.

    Returns:
        Engineered DataFrame with new features and unused columns dropped.
    """
    df = df.copy()

    # Title from Name
    df["Title"] = df["Name"].apply(extract_title)

    # Family size & IsAlone
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

    # Cabin Known
    df["CabinKnown"] = (~df["Cabin"].isnull()).astype(int)

    # Age bins
    df["AgeBin"] = pd.cut(
        df["Age"],
        bins=[0, 12, 18, 35, 50, 80],
        labels=["Child", "Teen", "Adult", "MidAge", "Senior"]
    )

    # Log Fare
    df["FareLog"] = df["Fare"].map(lambda x: np.log(x + 1))

    # Interaction feature
    df["Sex_Pclass"] = df["Sex"] + "_" + df["Pclass"].astype(str)

    # Drop unused columns
    drop_cols = ["PassengerId", "Name", "Ticket", "Cabin"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    return df


def get_age_bin(age: float) -> str:
    """Get age bin category for a single age value.

    Args:
        age: Passenger age.

    Returns:
        Age bin label string.
    """
    if age <= 12:
        return "Child"
    elif age <= 18:
        return "Teen"
    elif age <= 35:
        return "Adult"
    elif age <= 50:
        return "MidAge"
    else:
        return "Senior"
