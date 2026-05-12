# =========================================================
# CREDIT SCORING MODEL PROJECT
# =========================================================

# ---------------- IMPORT LIBRARIES ----------------

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

import matplotlib.pyplot as plt
import seaborn as sns

import joblib

# =========================================================
# LOAD DATASET
# =========================================================

print("Loading Dataset...")

data = pd.read_csv("credit_data.csv")

# =========================================================
# DISPLAY DATASET INFORMATION
# =========================================================

print("\nFirst 5 Rows:")
print(data.head())

print("\nDataset Shape:")
print(data.shape)

print("\nDataset Columns:")
print(data.columns)

print("\nDataset Information:")
print(data.info())

# =========================================================
# CHECK MISSING VALUES
# =========================================================

print("\nMissing Values:")
print(data.isnull().sum())

# Fill numerical missing values
data.fillna(data.median(numeric_only=True), inplace=True)

# =========================================================
# FEATURE ENGINEERING
# =========================================================

print("\nPerforming Feature Engineering...")

# Debt-to-Income Ratio
data["debt_income_ratio"] = data["loan_amnt"] / (
    data["person_income"] + 1
)

# =========================================================
# ENCODE CATEGORICAL COLUMNS
# =========================================================

print("\nEncoding Categorical Columns...")

categorical_columns = [

    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file"

]

data = pd.get_dummies(
    data,
    columns=categorical_columns,
    drop_first=True
)

# =========================================================
# FEATURES AND TARGET
# =========================================================

target_column = "loan_status"

X = data.drop(target_column, axis=1)

y = data[target_column]

# =========================================================
# TRAIN TEST SPLIT
# =========================================================

print("\nSplitting Dataset...")

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.2,

    random_state=42

)

# =========================================================
# FEATURE SCALING
# =========================================================

print("\nScaling Features...")

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# =========================================================
# CREATE MODELS
# =========================================================

models = {

    "Logistic Regression":
        LogisticRegression(max_iter=1000),

    "Decision Tree":
        DecisionTreeClassifier(random_state=42),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
}

# =========================================================
# TRAINING AND EVALUATION
# =========================================================

best_model = None
best_accuracy = 0

for model_name, model in models.items():

    print("\n================================================")
    print(f"MODEL: {model_name}")
    print("================================================")

    # ---------------- TRAIN MODEL ----------------

    model.fit(X_train, y_train)

    # ---------------- PREDICTIONS ----------------

    y_pred = model.predict(X_test)

    y_prob = model.predict_proba(X_test)[:, 1]

    # ---------------- EVALUATION METRICS ----------------

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(y_test, y_pred)

    recall = recall_score(y_test, y_pred)

    f1 = f1_score(y_test, y_pred)

    roc_auc = roc_auc_score(y_test, y_prob)

    # ---------------- PRINT METRICS ----------------

    print(f"\nAccuracy  : {accuracy:.4f}")

    print(f"Precision : {precision:.4f}")

    print(f"Recall    : {recall:.4f}")

    print(f"F1 Score  : {f1:.4f}")

    print(f"ROC AUC   : {roc_auc:.4f}")

    # ---------------- CLASSIFICATION REPORT ----------------

    print("\nClassification Report:")

    print(

        classification_report(
            y_test,
            y_pred
        )
    )

    # ---------------- CONFUSION MATRIX ----------------

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))

    sns.heatmap(

        cm,

        annot=True,

        fmt="d",

        cmap="Blues"

    )

    plt.title(f"Confusion Matrix - {model_name}")

    plt.xlabel("Predicted")

    plt.ylabel("Actual")

    plt.savefig(f"{model_name}_confusion_matrix.png")

    plt.close()

    # ---------------- SAVE BEST MODEL ----------------

    if accuracy > best_accuracy:

        best_accuracy = accuracy

        best_model = model

# =========================================================
# FEATURE IMPORTANCE
# =========================================================

print("\nGenerating Feature Importance...")

if isinstance(best_model, RandomForestClassifier):

    importance = best_model.feature_importances_

    feature_names = X.columns

    importance_df = pd.DataFrame({

        "Feature": feature_names,

        "Importance": importance
    })

    importance_df = importance_df.sort_values(

        by="Importance",

        ascending=False

    )

    print("\nFeature Importance:")

    print(importance_df)

    # ---------------- FEATURE IMPORTANCE GRAPH ----------------

    plt.figure(figsize=(12, 7))

    sns.barplot(

        x="Importance",

        y="Feature",

        data=importance_df

    )

    plt.title("Feature Importance")

    plt.savefig("feature_importance.png")

    plt.close()

# =========================================================
# SAVE BEST MODEL
# =========================================================

print("\nSaving Best Model...")

joblib.dump(

    best_model,

    "best_credit_model.pkl"

)

print("\nModel Saved Successfully!")

print(f"\nBest Accuracy: {best_accuracy:.4f}")

print("\nPROJECT COMPLETED SUCCESSFULLY")