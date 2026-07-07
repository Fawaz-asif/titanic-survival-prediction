<p align="center">
  <h1 align="center">🚢 Titanic Survival Prediction</h1>
  <p align="center">
    <strong>Machine Learning system with advanced feature engineering to predict Titanic passenger survival</strong>
  </p>
  <p align="center">
    <a href="#-model-performance">View Metrics</a> •
    <a href="#-quick-start">Quick Start</a> •
    <a href="#-feature-engineering">Feature Engineering</a> •
    <a href="#-web-application">Web App</a>
  </p>
</p>

---

## 📋 Overview

This project implements a complete machine learning pipeline for predicting **Titanic passenger survival**. It goes beyond basic approaches with **custom feature engineering** (title extraction, family grouping, interaction features) and a **production-ready deployment pipeline** using scikit-learn's `ColumnTransformer` and `Pipeline`.

Two training approaches are provided:

| Approach | Script | Description |
|----------|--------|-------------|
| **Multi-Model Comparison** | `src/train.py` | Compares 4 models (LR, SVM, DT, RF) with GridSearchCV |
| **Deployment Pipeline** | `src/train_pipeline.py` | End-to-end `Pipeline` with preprocessing + SMOTE + LR |

## ✨ Key Features

- **Advanced feature engineering** — title extraction, family size, age binning, fare log transform, interaction features
- **Multi-model comparison** with automated GridSearchCV tuning
- **Production-ready pipeline** with `ColumnTransformer` for seamless deployment
- **SMOTE oversampling** for class balancing
- **Flask web application** with an interactive prediction form
- **CLI prediction tool** with input validation

## 📊 Model Performance

### Multi-Model Comparison (src/train.py)

Performance on held-out test set (20% stratified split):

| Model | Accuracy | F1-Score | Recall | Precision |
|-------|----------|----------|--------|-----------|
| **Random Forest** | **0.827** | **0.786** | **0.803** | **0.770** |
| SVM | 0.821 | 0.778 | 0.789 | 0.767 |
| Logistic Regression | 0.816 | 0.771 | 0.776 | 0.766 |
| Decision Tree | 0.793 | 0.740 | 0.750 | 0.731 |

### Deployment Pipeline (src/train_pipeline.py)

| Metric | Value |
|--------|-------|
| Accuracy | 0.816 |
| F1-Score | 0.771 |

> **Best Model**: Random Forest with feature engineering achieves **82.7% accuracy**

## 🧬 Feature Engineering

The system creates **7 new features** from the raw Titanic data:

| Feature | Source | Description |
|---------|--------|-------------|
| `Title` | `Name` | Extracted & normalized (Mr, Mrs, Miss, Master, Officer, Noble) |
| `FamilySize` | `SibSp + Parch + 1` | Total family members aboard |
| `IsAlone` | `FamilySize == 1` | Binary: traveling alone or not |
| `CabinKnown` | `Cabin` | Binary: cabin number available or not |
| `AgeBin` | `Age` | Category: Child/Teen/Adult/MidAge/Senior |
| `FareLog` | `log(Fare + 1)` | Log-transformed fare (reduces skewness) |
| `Sex_Pclass` | `Sex + Pclass` | Interaction: gender × passenger class |

### Title Normalization Map

```
Mlle, Ms      → Miss
Mme           → Mrs
Capt, Col, Major, Dr, Rev → Officer
Countess, Lady, Sir, Jonkheer, Don, Dona → Noble
```

## 📦 Dataset

| Property | Value |
|----------|-------|
| **Source** | [Kaggle Titanic Dataset](https://www.kaggle.com/c/titanic) |
| **Samples** | 891 passengers |
| **Features** | 11 original → 18 after engineering |
| **Target** | Survived (0 = No, 1 = Yes) |
| **Class Split** | 549 died (61.6%), 342 survived (38.4%) |

### Original Features

| Feature | Type | Description |
|---------|------|-------------|
| PassengerId | Numeric | Unique identifier (dropped) |
| Pclass | Numeric | Ticket class (1st, 2nd, 3rd) |
| Name | String | Passenger name (used for title extraction) |
| Sex | Categorical | male / female |
| Age | Numeric | Age in years (177 missing → median imputed) |
| SibSp | Numeric | # siblings/spouses aboard |
| Parch | Numeric | # parents/children aboard |
| Ticket | String | Ticket number (dropped) |
| Fare | Numeric | Passenger fare |
| Cabin | String | Cabin number (687 missing → used for CabinKnown) |
| Embarked | Categorical | Port: C (Cherbourg), Q (Queenstown), S (Southampton) |

## 🚀 Quick Start

### Prerequisites

```bash
Python 3.8+
pip install -r requirements.txt
```

### Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/titanic-survival-prediction.git
cd titanic-survival-prediction

# Install dependencies
pip install -r requirements.txt
```

### Train Models

```bash
# Option 1: Multi-model comparison
python src/train.py

# Option 2: Deployment pipeline (recommended for production)
python src/train_pipeline.py
```

### Run CLI Prediction

```bash
python src/predict.py
```

Enter passenger details when prompted — the system automatically computes all engineered features.

### 🌐 Web Application

```bash
python app/app.py
```

Open `http://localhost:5001` in your browser.

**Features:**
- Interactive form with dropdowns for categorical fields
- Auto-fills title based on age and gender
- Displays survival probability as percentages
- Input validation and error handling

## 📁 Project Structure

```
titanic-survival-prediction/
├── README.md                      # This file
├── requirements.txt               # Python dependencies
├── .gitignore                     # Git ignore rules
├── data/
│   └── Titanic-Dataset.csv        # Kaggle Titanic dataset
├── src/
│   ├── feature_engineering.py     # Reusable FE functions
│   ├── train.py                   # Multi-model comparison
│   ├── train_pipeline.py          # Deployment pipeline training
│   └── predict.py                 # CLI prediction tool
├── models/                        # Saved artifacts (git-ignored)
│   ├── best_model.pkl             # Best model from multi-comparison
│   ├── pipeline_model.pkl         # Full deployment pipeline
│   ├── scaler.pkl                 # Fitted StandardScaler
│   └── feature_names.pkl          # Training feature names
├── app/
│   ├── app.py                     # Flask web application
│   └── templates/
│       └── index.html             # Prediction form UI
└── results/                       # Generated visualizations
```

## 🔧 Technical Details

### Preprocessing Pipeline
1. **Feature Engineering**: Title extraction, family grouping, age binning, etc.
2. **Missing Values**: Median (numeric) / mode (categorical) imputation
3. **Encoding**: One-hot encoding with `drop_first=True`
4. **Scaling**: `StandardScaler` (multi-model) or `ColumnTransformer` (pipeline)
5. **Class Balancing**: SMOTE oversampling on training data only

### Deployment Pipeline Architecture

```
Input → ColumnTransformer → SMOTE → Logistic Regression → Output
            ├─ StandardScaler (numeric features)
            └─ OneHotEncoder (categorical features)
```

The pipeline handles all preprocessing internally, so raw user input can be passed directly.

### Hyperparameter Search Spaces

<details>
<summary>Click to expand</summary>

**Logistic Regression**
- `penalty`: l2
- `C`: [1, 10, 100]
- `solver`: [liblinear, saga]
- `class_weight`: balanced

**SVM**
- `C`: [0.1, 1, 10]
- `kernel`: [linear, rbf, poly]
- `gamma`: [scale, auto]
- `class_weight`: balanced

**Random Forest**
- `n_estimators`: [100, 200, 300]
- `max_depth`: [None, 5, 10]
- `min_samples_split`: [2, 5, 10]
- `class_weight`: balanced

**Pipeline (GridSearchCV)**
- `classifier__C`: [1, 10, 100]
- `classifier__solver`: [liblinear, saga]
- `classifier__penalty`: l2

</details>

## 🛠️ Built With

- **Python 3.8+**
- **scikit-learn** — ML models, pipelines, preprocessing
- **imbalanced-learn** — SMOTE oversampling, ImbPipeline
- **pandas / numpy** — Data manipulation
- **Flask** — Web application framework
- **joblib** — Model serialization

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 🙏 Acknowledgments

- Dataset: [Kaggle Titanic Competition](https://www.kaggle.com/c/titanic)
- Original data collected by the British Board of Trade
