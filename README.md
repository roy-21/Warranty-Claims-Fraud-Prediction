# 🛡️ Warranty Claims Fraud Prediction

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/ML-Scikit--Learn%20%7C%20XGBoost%20%7C%20LightGBM-orange.svg)](https://scikit-learn.org/)
[![Imbalance Handling](https://img.shields.io/badge/Technique-SMOTE-green.svg)](https://imbalanced-learn.org/)
[![Explainable AI](https://img.shields.io/badge/XAI-SHAP-brightgreen.svg)](https://shap.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end Machine Learning pipeline designed to detect and predict **fraudulent warranty claims** in consumer electronics (ACs & TVs). This project tackles severe **class imbalance (~9.8% fraud)** using **SMOTE** and class weights, engineers domain-specific risk ratios, benchmarks gradient boosting models (**XGBoost & LightGBM**), and leverages **Explainable AI (SHAP)** with **probability threshold optimization** to achieve **66.7% fraud detection recall** on the test set (6 of 9 frauds caught at a 0.15 threshold).

---

## 📌 Problem Overview & Business Impact

Warranty fraud causes manufacturers and insurance providers to lose millions annually. Detecting fraud early protects company margins while ensuring legitimate customer claims are approved swiftly.

- **Dataset**: 358 claims × 20 columns (19 features + the `Fraud` label), extended to 29 columns by feature engineering
- **Target**: `Fraud` (1 = Fraudulent Claim, 0 = Genuine Claim)
- **Core Challenge**: High class imbalance — only **35 of 358 claims (~9.8%)** are fraud. A naive model predicting all claims as genuine achieves 90.2% accuracy but catches **0%** fraud.

---

## 🏗️ End-to-End Pipeline Architecture

```mermaid
graph LR
    A[Raw Claim Data] --> B[Exploratory Data Analysis]
    B --> C[Feature Engineering & Ratios]
    C --> D[ColumnTransformer Preprocessing]
    D --> E[SMOTE / Class Weights]
    E --> F[Model Training: XGBoost / LightGBM / RF]
    F --> G[5-Fold Stratified Cross-Validation]
    G --> H[Threshold Optimization 0.15]
    H --> I[SHAP Interpretability]
```

1. **Exploratory Data Analysis (EDA)**: Geography (region, state, area, city), customer profiles, product types and part issues, service centres, claim value, product age, purchase channel, call duration and claim purpose.
2. **Domain-Specific Feature Engineering** (20 → 29 columns):
   - `Total_AC_Issues`, `Total_TV_Issues`, `Total_Issues`: aggregated part failures across AC & TV parts.
   - `Has_No_Issue`: claim filed without any hardware part failure.
   - `Claim_Per_Product_Age`: claim value relative to product age.
   - `Claim_Per_Call_Duration`: claim value per minute of customer-care call.
   - `Is_Early_Claim`: claim submitted within 45 days of purchase.
   - `Is_Short_Call`: call of 2 minutes or less.
   - `Is_High_Claim`: claim value above the 75th percentile.
3. **Leakage-Free Preprocessing**: `ColumnTransformer` with `RobustScaler` (resistant to financial outliers) and `OneHotEncoder`, fitted on the training data only and refitted inside every CV fold. Stratified 75/25 split: 268 training and 90 test claims (9 frauds in the test set).
4. **Class Imbalance Handling**: `SMOTE` (Synthetic Minority Over-sampling Technique) for XGBoost, applied to training data only (26 → 242 fraud examples in the training split, and inside each CV training fold); `class_weight='balanced'` for Random Forest and LightGBM.
5. **Modern Gradient Boosters**: `XGBoost` & `LightGBM` alongside `Balanced Random Forest`, compared with Logistic Regression and Decision Tree baselines.
6. **Cost-Sensitive Threshold Optimization**: Tuning XGBoost's decision boundary from 0.50 down to 0.15 to maximize fraud capture without overwhelming investigators.
7. **Model Interpretability (Explainable AI)**: `SHAP (TreeExplainer)` on the XGBoost model to unpack black-box model decisions.

---

## 📊 Benchmark Results

### Test Set Comparison (90 claims, 9 frauds)

| Model | Recall (Fraud Caught) | Precision | F1-Score | ROC-AUC | PR-AUC |
|---|:---:|:---:|:---:|:---:|:---:|
| **Logistic Regression (Baseline)** | 0.0% *(Missed all)* | 0.0% | 0.0000 | 0.7023 | 0.1914 |
| **Decision Tree (Baseline)** | 33.3% | 33.3% | 0.3333 | 0.6756 | 0.2546 |
| **Random Forest (Balanced)** | 44.4% | 25.0% | 0.3200 | 0.6749 | 0.1878 |
| **LightGBM (Balanced)** | 44.4% | 22.2% | 0.2963 | 0.6475 | 0.1663 |
| **XGBoost (SMOTE), 0.50 threshold** | 22.2% | 18.2% | 0.2000 | 0.7071 | 0.1817 |
| **XGBoost (SMOTE), 0.15 threshold** | **66.7%** | **25.0%** | **0.364** | **0.7071** | 0.1817 |

### Threshold Tuning (XGBoost, test set)

| Threshold | Frauds Caught | False Alarms | Recall | Precision | F1-Score |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **0.15** | **6/9** | 18 | **66.7%** | 25.0% | **0.364** |
| 0.20 | 5/9 | 17 | 55.6% | 22.7% | 0.323 |
| 0.25 | 4/9 | 15 | 44.4% | 21.1% | 0.286 |
| 0.30 | 4/9 | 15 | 44.4% | 21.1% | 0.286 |
| 0.35 | 3/9 | 14 | 33.3% | 17.6% | 0.231 |
| 0.40 | 3/9 | 11 | 33.3% | 21.4% | 0.261 |
| 0.50 | 2/9 | 9 | 22.2% | 18.2% | 0.200 |

### 5-Fold Stratified Cross-Validation Summary (0.50 threshold)
- **LightGBM (Balanced)**: Mean Recall = **51.4%** | Mean ROC-AUC = **0.671** | Mean PR-AUC = 0.251
- **Random Forest (Balanced)**: Mean Recall = **31.4%** | Mean ROC-AUC = **0.706** | Mean PR-AUC = 0.304
- **XGBoost (SMOTE)**: Mean Recall = **14.3%** | Mean ROC-AUC = **0.665** | Mean PR-AUC = 0.239

> **Note:** the threshold was picked on the same 90-claim test set (there is no separate validation set), and that test set has only 9 frauds, so the 66.7% recall is an optimistic estimate. In cross-validation at the default 0.50 threshold, LightGBM has the highest mean recall.

---

## 🔍 Key Findings & SHAP Explainability

1. **Purchase Channel Risk**: `Purchased_from_Manufacturer` is the strongest SHAP feature and pushes predictions toward fraud, while dealer purchases push away from it. The raw data agrees: 27 of the 35 fraud claims come from products bought directly from the manufacturer (20.0% of those claims, against 3.6% for dealer and internet purchases).
2. **Claim Value vs Effort**: a high claim value per minute of customer-care call (`Claim_Per_Call_Duration`, the 2nd strongest feature) and a high `Claim_Value` push predictions toward fraud.
3. **Customer and Service Centre**: business customers (13.4% fraud vs 7.6% for personal) and claims handled by Service Centre 14 (the 4th strongest SHAP feature) lean toward fraud. In the raw data, centres 13 and 14 have the highest fraud rates (14.1% and 12.2%).
4. **Threshold Impact**: In warranty fraud, a False Negative (missing fraud) is significantly more expensive than a False Positive (manual inspection). Lowering the threshold from 0.50 to **0.15** raises fraud capture from **22.2% to 66.7%** (2 → 6 of 9), at the cost of 18 false alarms instead of 9.

---

## 📂 Repository Structure

```
├── warranty-claims-fraud-prediction.ipynb  # 🚀 Main Jupyter Notebook (EDA, ML & SHAP)
├── df_Clean.csv                            # 📊 Cleaned historical claims dataset
├── requirements.txt                        # 📦 Project dependencies
├── LICENSE                                 # 📜 MIT License
└── README.md                               # 📖 Documentation
```

