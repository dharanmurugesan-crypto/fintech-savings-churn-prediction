
import pandas as pd
import joblib

# 1. Load cleaned dataset and trained model
df = pd.read_csv("dataset/fintech_savings_cleaned.csv")
model = joblib.load("fintech_churn_model.pkl")

# 2. Prepare customer features
customer_ids = df["customer_id"]
X = df.drop(columns=["customer_id", "churn_90d"])

# 3. Predict churn probabilities
probabilities = model.predict_proba(X)[:, 1]

# 4. Create customer risk report
risk_report = pd.DataFrame({
    "customer_id": customer_ids,
    "churn_probability": probabilities
})

# 5. Assign risk categories
def assign_risk(probability):
    if probability >= 0.70:
        return "High"
    elif probability >= 0.40:
        return "Medium"
    else:
        return "Low"

risk_report["risk_category"] = (
    risk_report["churn_probability"].apply(assign_risk)
)

# 6. Predict churn using selected threshold
risk_report["predicted_churn"] = (
    risk_report["churn_probability"] >= 0.70
).astype(int)

# 7. Save CSV report
risk_report.to_csv(
    "customer_churn_risk_report.csv",
    index=False
)

print("Customer risk report created successfully!")

print("\nRisk category distribution:")
print(risk_report["risk_category"].value_counts())

print("\nSample customer predictions:")
print(risk_report.head(10))

print("\nCSV file saved successfully!")
