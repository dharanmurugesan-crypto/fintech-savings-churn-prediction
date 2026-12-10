
import pandas as pd
import numpy as np

# 1. Load original dataset
df = pd.read_csv("dataset/fintech_savings_dormancy.csv")

print("Original shape:", df.shape)


# 2. Handle invalid ages
df.loc[
    (df["age"] < 18) | (df["age"] > 100),
    "age"
] = np.nan


# 3. Handle missing numerical values
numerical_cols = [
    "age",
    "annual_income_inr",
    "monthly_spend_inr",
    "average_balance_inr",
    "failed_payments_6m",
    "days_since_last_login"
]

for col in numerical_cols:
    df[col] = df[col].fillna(df[col].median())


# 4. Handle missing categorical values
categorical_cols = [
    "employment_type",
    "app_plan"
]

for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])


# 5. IQR outlier treatment
outlier_cols = [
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

# Columns that should contain whole numbers
discrete_cols = [
    "age",
    "account_tenure_months",
    "monthly_transactions",
    "failed_payments_6m",
    "support_tickets_6m",
    "days_since_last_login"
]

for col in outlier_cols:

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    # Keep discrete values as whole numbers
    if col in discrete_cols:
        lower_limit = np.ceil(lower_limit)
        upper_limit = np.floor(upper_limit)

    df[col] = df[col].clip(
        lower=lower_limit,
        upper=upper_limit
    )


# 6. Ensure count columns remain whole numbers
for col in discrete_cols:
    df[col] = df[col].round().astype(int)


# 7. Verify cleaned dataset
print("\nMissing values:")
print(df.isnull().sum())

print("\nTotal missing values:", df.isnull().sum().sum())

print("\nFinal dataset shape:", df.shape)


# 8. Save cleaned dataset
df.to_csv(
    "dataset/fintech_savings_cleaned.csv",
    index=False
)

print("\nCleaned dataset saved successfully!")
