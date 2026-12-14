# Project 04: First Machine Learning Classifier (Titanic Survival)

**InternCircle — Data Science & AI Internship | Project 04**

## Overview
A supervised machine learning classification workflow using Scikit-Learn's `DecisionTreeClassifier` to predict Titanic passenger survival (`survived`) from `pclass`, `sex`, `age`, and `fare`, compared against a majority-class baseline and evaluated for overfitting across tree depths 1–12.

## Pipeline Highlights
- **Leakage-Free Preprocessing:** Stratified 80/20 split (`712` train / `179` test) performed *before* imputing the `177` missing `age` entries from training-set `(pclass, sex)` medians.
- **Baseline Comparison:** Compares `DecisionTreeClassifier(max_depth=4, random_state=42)` against a `DummyClassifier(strategy="most_frequent")` baseline (~61.5% test accuracy).
- **Full Evaluation:** Reports unseen test accuracy, MSE, precision/recall, an annotated confusion matrix (`confusion_matrix.png`), feature importances (`feature_importance.png`), and a `max_depth` 1–12 overfitting curve (`overfitting_depth_curve.png`).

## Project Structure
```text
titanic-ml-classifier-interncircle/
├── titanic_classifier.ipynb     # End-to-end Scikit-Learn training & evaluation notebook
├── RESULTS_AND_LIMITATIONS.md   # Write-up template for results and model limitations
├── requirements.txt             # Python dependencies
├── .gitignore                   # Ignored local/temp files
└── README.md                    # Project overview and run instructions
```
*(Running the notebook in Colab also saves `confusion_matrix.png`, `overfitting_depth_curve.png`, and `feature_importance.png` at 150 dpi.)*

## How to Run
### Option 1: Google Colab (Recommended)
1. Open [Google Colab](https://colab.research.google.com/).
2. Click **File → Upload notebook** and select `titanic_classifier.ipynb`.
3. Click **Runtime → Restart session and run all**.

### Option 2: Local Jupyter
```bash
pip install -r requirements.txt
jupyter notebook titanic_classifier.ipynb
```
