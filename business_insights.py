
import pandas as pd

# Load cleaned dataset
df = pd.read_csv("dataset/fintech_savings_cleaned.csv")

# 1. Churn rate by customer categories
categorical_cols = [
    "region",
    "employment_type",
    "app_plan",
    "risk_segment",
    "has_savings_goal",
    "auto_save_enabled"
]

print("CHURN RATE BY CUSTOMER GROUP")
print("=" * 50)

for col in categorical_cols:
    print(f"\nChurn rate by {col}:")
    churn_rate = (
        df.groupby(col)["churn_90d"]
        .mean()
        .mul(100)
        .round(2)
    )
    print(churn_rate)

# 2. Compare numerical features
numerical_cols = [
    "age",
    "annual_income_inr",
    "account_tenure_months",
    "monthly_transactions",
    "monthly_spend_inr",
    "average_balance_inr",
    "failed_payments_6m",
    "support_tickets_6m",
    "days_since_last_login"
]


print("\n\nNUMERICAL FEATURE COMPARISON")
print("=" * 50)

comparison = df.groupby("churn_90d")[numerical_cols].mean().round(2)

comparison.index = ["No Churn", "Churn"]

print(comparison.T.to_string())

print("\nBusiness insights analysis completed!")



