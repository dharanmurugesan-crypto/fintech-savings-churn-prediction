
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

# 1. Load dataset
df = pd.read_csv("dataset/fintech_savings_cleaned.csv")

X = df.drop(columns=["customer_id", "churn_90d"])
y = df["churn_90d"]

# 2. Identify columns
categorical_cols = [
    "region", "employment_type", "app_plan", "risk_segment"
]

numerical_cols = [
    col for col in X.columns if col not in categorical_cols
]

# 3. Preprocessing
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_cols),
    ("cat", categorical_pipeline, categorical_cols)
])

# 4. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 5. Create Logistic Regression pipeline
final_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

# 6. Train on all training data
final_model.fit(X_train, y_train)

# 7. Predict probabilities on test data
test_probabilities = final_model.predict_proba(X_test)[:, 1]

# 8. Apply selected threshold
best_threshold = 0.70

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

# 9. Evaluate model
print("\nFINAL TEST RESULTS")
print("=" * 45)

print("Selected threshold:", best_threshold)

print("Accuracy:",
      round(accuracy_score(y_test, test_predictions), 4))

print("Precision:",
      round(precision_score(y_test, test_predictions, zero_division=0), 4))

print("Recall:",
      round(recall_score(y_test, test_predictions, zero_division=0), 4))

print("F1-score:",
      round(f1_score(y_test, test_predictions, zero_division=0), 4))

print("ROC-AUC:",
      round(roc_auc_score(y_test, test_probabilities), 4))

print("PR-AUC:",
      round(average_precision_score(y_test, test_probabilities), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

print("\nClassification Report:")
print(classification_report(y_test, test_predictions))

# 10. Save trained model
joblib.dump(final_model, "fintech_churn_model.pkl")

print("\nModel saved successfully!")
