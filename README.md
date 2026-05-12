# Credit Scoring Model using Machine Learning

## Project Overview

This project predicts an individual's creditworthiness using Machine Learning algorithms based on financial and credit-related information.

The system classifies customers into:

- Low Credit Risk
- High Credit Risk

using historical loan and financial data.

---

# Objective

The objective of this project is to:

- Predict loan default risk
- Improve lending decisions
- Reduce financial losses
- Automate credit evaluation process

---

# Dataset Information

The dataset contains customer financial and loan information.

## Features Used

| Feature | Description |
|---|---|
| person_age | Customer age |
| person_income | Customer income |
| person_home_ownership | Home ownership type |
| person_emp_length | Employment length |
| loan_intent | Purpose of loan |
| loan_grade | Loan grade |
| loan_amnt | Loan amount |
| loan_int_rate | Interest rate |
| loan_percent_income | Loan percentage of income |
| cb_person_default_on_file | Historical default |
| cb_person_cred_hist_length | Credit history length |

## Target Variable

| Target | Meaning |
|---|---|
| loan_status = 0 | Low Risk |
| loan_status = 1 | High Risk |

---

# Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib

---

# Machine Learning Algorithms Used

## 1. Logistic Regression
Used for binary classification.

## 2. Decision Tree Classifier
Used for rule-based prediction.

## 3. Random Forest Classifier
Used for ensemble learning and better accuracy.

---

# Feature Engineering

The following feature was created:

## Debt-to-Income Ratio

:contentReference[oaicite:0]{index=0}

This feature helps the model understand financial burden.

---

# Project Workflow

1. Load Dataset
2. Data Cleaning
3. Handle Missing Values
4. Feature Engineering
5. Encode Categorical Variables
6. Train-Test Split
7. Feature Scaling
8. Model Training
9. Model Evaluation
10. Feature Importance Analysis
11. Save Trained Model

---

# Evaluation Metrics

The project evaluates models using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC

---

# Best Model Performance

## Random Forest Results

| Metric | Score |
|---|---|
| Accuracy | 92.94% |
| Precision | 94.98% |
| Recall | 71.97% |
| F1 Score | 81.89% |
| ROC-AUC | 93.50% |

---

# Feature Importance

Important features identified by the model:

- Debt-to-Income Ratio
- Loan Percentage Income
- Person Income
- Loan Interest Rate
- Home Ownership
- Loan Amount

---

# Output Files Generated

The project generates:

- `best_credit_model.pkl`
- `feature_importance.png`
- Confusion Matrix Images

---

# Installation

## Clone Repository

```bash
git clone <repository_link>
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Run Project

```bash
python credit_scoring.py
```

---

# Project Structure

```text
CREDIT_SCORING_MODEL/
│
├── venv/
├── credit_scoring.py
├── credit_data.csv
├── requirements.txt
├── README.md
├── best_credit_model.pkl
├── feature_importance.png
```

---

# Applications

This project can be used in:

- Banks
- NBFCs
- Loan Approval Systems
- FinTech Platforms
- Credit Risk Analysis

---

# Future Improvements

Possible future enhancements:

- XGBoost
- Deep Learning
- Real-Time Prediction API
- Streamlit Web App
- Explainable AI

---

# Conclusion

This project successfully predicts customer credit risk using Machine Learning techniques. Random Forest achieved the best performance with high accuracy and strong classification capability.

---

# Author

Raisa