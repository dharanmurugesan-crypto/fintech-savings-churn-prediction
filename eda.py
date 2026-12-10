
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv("dataset/fintech_savings_cleaned.csv")

sns.set_theme(style="whitegrid")

print("Dataset shape:", df.shape)

# 1. Overall churn distribution
print("\nChurn distribution:")
print(df["churn_90d"].value_counts())

print("\nChurn percentage:")
print(df["churn_90d"].value_counts(normalize=True) * 100)

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="churn_90d")
plt.title("Customer Churn Distribution")
plt.xlabel("Churn (0 = No, 1 = Yes)")
plt.ylabel("Number of Customers")
plt.savefig("churn_distribution.png")
plt.show()


# 2. Customer demographics - Age
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="age", bins=20, kde=True)
plt.title("Customer Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Customers")
plt.savefig("age_distribution.png")
plt.show()


# 3. Customer region
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="region")
plt.title("Customers by Region")
plt.xlabel("Region")
plt.ylabel("Number of Customers")
plt.savefig("region_distribution.png")
plt.show()


# 4. Employment type
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="employment_type")
plt.title("Customers by Employment Type")
plt.xticks(rotation=20)
plt.savefig("employment_distribution.png")
plt.show()


# 5. App plan
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="app_plan")
plt.title("Customers by App Plan")
plt.savefig("app_plan_distribution.png")
plt.show()


# 6. Average balance vs churn
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="churn_90d", y="average_balance_inr")
plt.title("Average Balance vs Customer Churn")
plt.xlabel("Churn (0 = No, 1 = Yes)")
plt.ylabel("Average Balance (INR)")
plt.savefig("balance_vs_churn.png")
plt.show()


# 7. Monthly transactions vs churn
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="churn_90d", y="monthly_transactions")
plt.title("Monthly Transactions vs Customer Churn")
plt.savefig("transactions_vs_churn.png")
plt.show()


# 8. Monthly spending vs churn
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="churn_90d", y="monthly_spend_inr")
plt.title("Monthly Spending vs Customer Churn")
plt.savefig("spending_vs_churn.png")
plt.show()


# 9. Login inactivity vs churn
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="churn_90d", y="days_since_last_login")
plt.title("Days Since Last Login vs Customer Churn")
plt.savefig("login_vs_churn.png")
plt.show()


# 10. Correlation heatmap
numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(12, 8))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Feature Correlation Heatmap")
plt.savefig("correlation_heatmap.png")
plt.show()

print("\nEDA completed successfully!")
