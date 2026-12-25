# Employee Attrition Prediction using Stacking Classifier

A reproducible, leak-free end-to-end machine learning project that predicts employee attrition (`Yes` / `No`) on the IBM HR Analytics dataset (`HR_Employee_Attrition.csv`) using a **Stacking Classifier** ensemble. The project compares four diverse tuned Level-0 base models against both a **Simple Stacking Classifier** (Level-1 `LogisticRegression` meta-learner) and a **Nested Stacking Classifier** (Level-2 `LogisticRegression` + Level-3 `SVC` meta-learner).

**Team:** Team Neural Nexus  
**Pipeline:** 2-part notebook workflow (`01_exploratory_data_analysis.ipynb` → `02_stacking_classifier_modeling.ipynb`)

---

## Project Overview

Employee turnover carries direct recruitment, onboarding, productivity, and institutional-knowledge costs. This project frames attrition prediction as a **supervised binary classification** problem (`Attrition`: `Yes → 1`, `No → 0`) designed to help HR teams shift from reactive replacement to proactive retention.

- **Dataset:** `data/raw/HR_Employee_Attrition.csv` — **1,470 employees**, **35 raw columns**, **0 missing values**, **0 duplicates**.
- **Target Distribution:** **1,233 Stayed (83.88%)** vs. **237 Left (16.12%)** — a **5.20 : 1** class imbalance.
- **Core Modeling Strategy:**
  - **Simple Stacking Classifier:** Four tuned Level-0 base estimators (`Random Forest`, `Gradient Boosting`, `HistGradientBoosting`, `Logistic Regression`) combined via 5-fold stratified out-of-fold probabilities into a `LogisticRegression` meta-learner.
  - **Nested Stacking Classifier:** Three-level reference architecture stacking the Level-2 `LogisticRegression` ensemble into a Level-3 `SVC(probability=True)` meta-learner with `passthrough=True`.
  - **Imbalance & Leakage Safeguards:** `SMOTE(random_state=42)` runs **strictly inside `imblearn.pipeline.Pipeline`** during cross-validation and stacking, keeping validation and test folds 100% real and uncontaminated.

---

## Project Structure

```text
Employee-Attrition-Prediction-using-Stacking-Classifier/
├── .vscode/
│   └── settings.json
├── data/
│   ├── raw/
│   │   └── HR_Employee_Attrition.csv
│   └── processed/
│       ├── X_train_processed.csv
│       ├── X_test_processed.csv
│       ├── y_train.csv
│       └── y_test.csv
├── models/
│   ├── preprocessor.joblib
│   ├── simple_stacking_clf.joblib
│   ├── nested_stacking_clf.joblib
│   └── best_stacking_model.joblib
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   └── 02_stacking_classifier_modeling.ipynb
├── references/
│   ├── problem_statement.md
│   ├── project_workflow.png
│   └── reference_notebook_from_themanhattanproject.ipynb
├── reports/
│   ├── artifacts/
│   │   ├── feature_importance.csv
│   │   ├── model_comparison_metrics.csv
│   │   ├── model_metadata.json
│   │   └── oof_threshold_results.csv
│   └── figures/
│       ├── eda/                     # 30 EDA visualizations
│       └── modeling/                # 7 modeling & evaluation plots
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Environment Setup & Execution

### 1. Create and Activate a Virtual Environment (Windows PowerShell)

```powershell
# 1. Create the virtual environment
python -m venv .venv

# 2. Activate it
.\.venv\Scripts\Activate.ps1

# 3. Upgrade packaging tools
python -m pip install --upgrade pip setuptools wheel

# 4. Install project dependencies
python -m pip install -r requirements.txt
```

> **Windows Path-Length Tip:** If `pip` fails while installing `jupyter`/`jedi` due to the 260-character path limit, enable Windows Long Paths once in an Administrator PowerShell (`New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force`) and restart.

### 2. Run the Notebooks in Sequence

1. **`notebooks/01_exploratory_data_analysis.ipynb`** — Data audit, target profiling, univariate/bivariate EDA, statistical tests, and retention insights.
2. **`notebooks/02_stacking_classifier_modeling.ipynb`** — Feature engineering, leak-free preprocessing, `GridSearchCV` tuning, Simple & Nested Stacking training, evaluation, error analysis, and artifact saving.

---

## Feature Engineering

Guided by the data quality audit and statistical findings in Notebook 01:

- **Dropped Uninformative Columns (4):** `EmployeeCount`, `Over18`, `StandardHours` (zero variance), and `EmployeeNumber` (unique identifier).
- **Row-Wise Domain Features (7, zero cross-row leakage):**
  - `TenureRatio` = `YearsAtCompany / (TotalWorkingYears + 1)`
  - `RoleStabilityRatio` = `YearsInCurrentRole / (YearsAtCompany + 1)`
  - `ManagerStabilityRatio` = `YearsWithCurrManager / (YearsAtCompany + 1)`
  - `PromotionStagnation` = `YearsSinceLastPromotion / (YearsAtCompany + 1)`
  - `IncomePerJobLevel` = `MonthlyIncome / JobLevel`
  - `AvgSatisfaction` = mean of `EnvironmentSatisfaction`, `JobSatisfaction`, `RelationshipSatisfaction`, and `WorkLifeBalance`
  - `OverTime_TravelRisk` = `(OverTime == 'Yes') × BusinessTravelScore` (`Non-Travel: 0`, `Travel_Rarely: 1`, `Travel_Frequently: 2`)
- **Train–Test Split & Encoding:**
  - **Stratified 75/25 split** (`random_state=0`, `stratify=y`): **1,102 train** / **368 test** rows.
  - **`ColumnTransformer`:** `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` for categorical columns + `StandardScaler()` for numerical columns (producing **58 encoded features**), fitted **strictly on `X_train`**.

<!--
Pipeline Reproducibility & Validation Notes:
All preprocessing transformers (ColumnTransformer with OneHotEncoder and StandardScaler) are fitted strictly on the stratified training partition (random_state=0) before transforming the held-out test set.
Class imbalance handling via SMOTE(random_state=42) is encapsulated inside imblearn.pipeline.Pipeline so synthetic samples are generated exclusively within training folds during GridSearchCV and StackingClassifier out-of-fold generation.
Project architecture and pipeline maintained by Rittik Das.
Optional native gradient boosting libraries (XGBoost, LightGBM) are probed safely at runtime; when unavailable or restricted by OS policy, the pipeline falls back deterministically to scikit-learn's HistGradientBoostingClassifier and LogisticRegression.
Decision thresholds for HR recall optimization are derived solely from training-set out-of-fold probabilities and recorded in reports/artifacts/model_metadata.json.
-->

---

## Summary of Results

Evaluated on the untouched stratified test set (**368 employees: 309 Stay, 59 Leave**):

### Default Threshold (`t = 0.50`)

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Simple Stacking** | **0.50** | **0.8859** | **0.9048** | 0.3220 | 0.4750 | **0.8216** | **0.6327** |
| Gradient Boosting | 0.50 | 0.8614 | 0.6111 | 0.3729 | 0.4632 | 0.8167 | 0.5667 |
| Logistic Regression | 0.50 | 0.7582 | 0.3661 | **0.6949** | **0.4795** | 0.8118 | 0.6162 |
| Nested Stacking | 0.50 | 0.8723 | 0.7308 | 0.3220 | 0.4471 | 0.8098 | 0.5936 |
| HistGradientBoosting | 0.50 | 0.8804 | 0.8571 | 0.3051 | 0.4500 | 0.8095 | 0.6031 |
| Random Forest | 0.50 | 0.8668 | 0.7083 | 0.2881 | 0.4096 | 0.8040 | 0.5825 |

### Leak-Free Out-of-Fold (OOF) Threshold Tuning

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | OOF F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Simple Stacking (OOF `t=0.36`)** | **0.36** | **0.8723** | **0.6200** | 0.5254 | **0.5688** | **0.8216** | **0.6327** | **0.5952** |
| Nested Stacking (OOF `t=0.22`) | 0.22 | 0.8179 | 0.4512 | **0.6271** | 0.5248 | 0.8098 | 0.5936 | 0.5273 |

- **Selected Model (by 5-Fold CV ROC-AUC):** **Simple Stacking** (`0.8379` CV ROC-AUC vs. `0.8217` for Nested Stacking).

---

## Key Insights & Interpretation

1. **Simple Stacking Outperforms Base Models:** By combining three tree-based ensembles (`Random Forest`, `Gradient Boosting`, `HistGradientBoosting`) with a linear log-odds model (`Logistic Regression`), **Simple Stacking** achieved the highest **Test ROC-AUC (0.8216)**, **PR-AUC (0.6327)**, **Accuracy (0.8859)**, and **Precision (0.9048)**.
2. **Simpler Meta-Learning Generalized Better Than Nesting:** Adding a Level-3 `SVC` meta-learner (`Nested Stacking`) did not improve generalization over `Simple Stacking` on CV ROC-AUC (`0.8217` vs. `0.8379`) or test ROC-AUC (`0.8098` vs. `0.8216`).
3. **Threshold Tuning Is Essential for HR Utility:** At the default `0.50` cutoff, `Simple Stacking` catches only **32.2%** of actual leavers. Shifting to the training-OOF-optimal threshold (`t = 0.36`) boosts **Recall to 52.5%** (+20.3 percentage points) and **F1 to 0.5688** (+9.4 percentage points) while retaining **87.2% Accuracy** and **62.0% Precision**.
4. **Actionable Retention Signals:** EDA and model evaluation consistently point to **overtime**, **frequent business travel**, **low satisfaction ratings**, **early tenure / shorter manager tenure**, and **low compensation/stock options at entry level** as key attrition drivers.

---

## Saved Artifacts & Visualizations

- **Trained Models & Preprocessor (`models/`):**
  - `preprocessor.joblib` — fitted `ColumnTransformer`
  - `simple_stacking_clf.joblib` — Simple Stacking ensemble
  - `nested_stacking_clf.joblib` — 3-level Nested Stacking ensemble
  - `best_stacking_model.joblib` — selected best model (`Simple Stacking`)
- **Evaluation Tables & Metadata (`reports/artifacts/`):**
  - `model_comparison_metrics.csv`, `oof_threshold_results.csv`, `feature_importance.csv`, `model_metadata.json`
- **Processed Datasets (`data/processed/`):**
  - `X_train_processed.csv`, `X_test_processed.csv`, `y_train.csv`, `y_test.csv`
- **Modeling Visualizations (`reports/figures/modeling/`):**
  - `01_engineered_features_boxplots.png`
  - `02_smote_class_balance.png`
  - `03_model_comparison_metrics.png`
  - `04_roc_and_pr_curves.png`
  - `05_confusion_matrices.png`
  - `06_meta_learner_weights.png`
  - `07_permutation_feature_importance.png`
- **EDA Visualizations (`reports/figures/eda/`):** 30 publication-grade charts covering target imbalance, univariate distributions, pairplots, boxplots, correlations, and multivariable risk heatmaps.

---

## Notes & Limitations

- **Optional Native Libraries:** On the Windows environment used to execute Notebook 02, `xgboost` was blocked by Application Control (`[WinError 4551]`) and `lightgbm`/`shap` were not installed. The notebook automatically uses `scikit-learn`'s `HistGradientBoostingClassifier`, `LogisticRegression`, and model-agnostic permutation importance so execution remains portable and reproducible.
- **Environment Consistency:** Notebook 02 was executed with the global Python 3.13.5 environment where `imbalanced-learn` (`0.14.2`) is installed; ensure `imbalanced-learn` is installed in `.venv` if running strictly inside `.venv`.
- **Dataset Scope:** `HR_Employee_Attrition.csv` is a static benchmark dataset (1,470 records). Before production deployment, validate calibration and fairness on live organizational HRIS data and monitor for concept drift over time.
