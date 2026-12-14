# Results & Limitations Write-Up: Titanic Survival Classifier

**InternCircle — Project 04 | Data Science & AI**

## 1. Prediction Task
Predict whether a Titanic passenger survived (`survived` = `1` or `0`) using four features: ticket class (`pclass`), sex (`sex` encoded as `female = 1`, `male = 0`), age (`age`), and ticket fare (`fare`).

## 2. Dataset & Evaluation Setup
- **Dataset:** Seaborn `titanic` dataset (`891` rows, `5` columns selected).
- **Missing Value Handling:** Only `age` had missing values (`177` rows). To preserve sample size and prevent data leakage, missing ages were imputed using training-set `(pclass, sex)` medians after splitting.
- **Train/Test Split:** Stratified 80/20 split (`train_test_split(..., test_size=0.2, random_state=42, stratify=y)`) yielding **712 training rows** and **179 test rows** (`38.4%` survival rate).
- **Majority-Class Baseline:** Always predicting `0` (did not survive) achieves **61.6%** accuracy (`549 / 891`).
- **Evaluation:** Full unseen test accuracy, MSE, confusion matrix (`confusion_matrix.png`), feature importances (`feature_importance.png`), and `max_depth` 1–12 overfitting curve (`overfitting_depth_curve.png`) are computed and rendered inside `titanic_classifier.ipynb` (which also regenerates this file with exact run numbers).

## 3. Honest Limitations
1. **Small Sample Size:** With `891` total passengers and only `179` test samples, test metrics can fluctuate across different random splits.
2. **Imputed Ages:** `177` ages (~19.9%) were estimated from training-set group medians rather than directly observed.
3. **Simple Feature Set & Single Tree:** The model uses only 4 features (`pclass`, `sex`, `age`, `fare`)—omitting family counts (`sibsp`, `parch`) and embarkation port—and a single decision tree has higher variance than ensemble models such as Random Forests.
