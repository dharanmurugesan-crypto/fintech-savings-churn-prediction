
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from sqlalchemy import create_engine, URL, text


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="FinTech Churn Prediction",
    page_icon="🏦",
    layout="wide"
)

st.title("🏦 FinTech Customer Churn Prediction")
st.write("Customer analytics and 90-day churn prediction dashboard")

st.divider()


# --------------------------------------------------
# 2. POSTGRESQL DATABASE CONNECTION
# --------------------------------------------------

st.sidebar.header("PostgreSQL Connection")

username = st.sidebar.text_input(
    "Username",
    value="postgres"
)

password = st.sidebar.text_input(
    "Password",
    type="password"
)

host = st.sidebar.text_input(
    "Host",
    value="localhost"
)

port = st.sidebar.text_input(
    "Port",
    value="5432"
)

database = st.sidebar.text_input(
    "Database",
    value="finetech_churn"
)

if st.sidebar.button("Connect to Database"):

    try:
        connection_url = URL.create(
            drivername="postgresql+psycopg2",
            username=username,
            password=password,
            host=host,
            port=int(port),
            database=database
        )

        engine = create_engine(connection_url)

        with engine.connect() as connection:
            customer_data = pd.read_sql(
                text("SELECT * FROM customers"),
                connection
            )

        st.session_state["customer_data"] = customer_data

        st.sidebar.success("Connected successfully!")

    except Exception as e:
        st.sidebar.error("Database connection failed.")
        st.error(f"Error: {e}")


# --------------------------------------------------
# 3. CUSTOMER OVERVIEW DASHBOARD
# --------------------------------------------------

if "customer_data" in st.session_state:

    df = st.session_state["customer_data"]

    total_customers = len(df)

    churned_customers = int(
        (df["churn_90d"] == 1).sum()
    )

    active_customers = int(
        (df["churn_90d"] == 0).sum()
    )

    churn_rate = (
        churned_customers / total_customers * 100
        if total_customers > 0 else 0
    )

    st.header("Customer Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Customers",
        f"{total_customers:,}"
    )

    col2.metric(
        "Churned Customers",
        f"{churned_customers:,}"
    )

    col3.metric(
        "Active Customers",
        f"{active_customers:,}"
    )

    col4.metric(
        "Churn Rate",
        f"{churn_rate:.2f}%"
    )

    st.divider()

    st.subheader("Customer Churn Distribution")

    churn_chart = pd.DataFrame({
        "Customer Status": ["Active", "Churned"],
        "Customers": [
            active_customers,
            churned_customers
        ]
    })

    st.bar_chart(
        churn_chart.set_index("Customer Status")
    )

else:

    st.info(
        "Connect to PostgreSQL using the sidebar "
        "to view customer analytics."
    )


# --------------------------------------------------
# 4. CUSTOMER CHURN PREDICTION
# --------------------------------------------------

st.divider()

st.header("Customer Churn Prediction")

st.write(
    "Enter customer details below to predict "
    "the probability of churn within 90 days."
)


# Load the trained model

model_path = (
    Path(__file__).resolve().parent
    / "fintech_churn_model.pkl"
)

try:
    model = joblib.load(model_path)

    st.success("Churn prediction model loaded successfully.")

except Exception as e:
    model = None
    st.error(f"Could not load the trained model: {e}")


# --------------------------------------------------
# 5. CUSTOMER INPUT FORM
# --------------------------------------------------

if model is not None:

    with st.form("customer_prediction_form"):

        st.subheader("Customer Details")

        col1, col2 = st.columns(2)

        with col1:

            age = st.number_input(
                "Age",
                min_value=18,
                max_value=100,
                value=30
            )

            region = st.selectbox(
                "Region",
                ["Metro", "Tier 1", "Tier 2", "Rural"]
            )

            employment_type = st.selectbox(
                "Employment Type",
                [
                    "Salaried",
                    "Self-employed",
                    "Gig/Contract",
                    "Unemployed",
                    "Student"
                ]
            )

            annual_income_inr = st.number_input(
                "Annual Income (INR)",
                min_value=0,
                value=500000
            )

            account_tenure_months = st.number_input(
                "Account Tenure (Months)",
                min_value=0,
                value=12
            )

            app_plan = st.selectbox(
                "App Plan",
                ["Basic", "Plus", "Premium"]
            )

            risk_segment = st.selectbox(
                "Risk Segment",
                ["Low", "Medium", "High"]
            )

            monthly_transactions = st.number_input(
                "Monthly Transactions",
                min_value=0,
                value=8
            )

        with col2:

            monthly_spend_inr = st.number_input(
                "Monthly Spend (INR)",
                min_value=0,
                value=1000
            )

            average_balance_inr = st.number_input(
                "Average Balance (INR)",
                min_value=0,
                value=5000
            )

            failed_payments_6m = st.number_input(
                "Failed Payments (Last 6 Months)",
                min_value=0,
                value=0
            )

            support_tickets_6m = st.number_input(
                "Support Tickets (Last 6 Months)",
                min_value=0,
                value=0
            )

            days_since_last_login = st.number_input(
                "Days Since Last Login",
                min_value=0,
                value=5
            )

            has_savings_goal = st.selectbox(
                "Has Savings Goal?",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

            auto_save_enabled = st.selectbox(
                "Auto Save Enabled?",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

        predict_button = st.form_submit_button(
            "Predict Churn"
        )


    # --------------------------------------------------
    # 6. DISPLAY PREDICTION RESULT
    # --------------------------------------------------

    if predict_button:

        customer = pd.DataFrame([{
            "age": age,
            "region": region,
            "employment_type": employment_type,
            "annual_income_inr": annual_income_inr,
            "account_tenure_months": account_tenure_months,
            "app_plan": app_plan,
            "risk_segment": risk_segment,
            "monthly_transactions": monthly_transactions,
            "monthly_spend_inr": monthly_spend_inr,
            "average_balance_inr": average_balance_inr,
            "failed_payments_6m": failed_payments_6m,
            "support_tickets_6m": support_tickets_6m,
            "days_since_last_login": days_since_last_login,
            "has_savings_goal": has_savings_goal,
            "auto_save_enabled": auto_save_enabled
        }])

        try:

            churn_probability = model.predict_proba(
                customer
            )[0][1]

            threshold = 0.70

            if churn_probability >= threshold:
                risk_category = "High"
                prediction = "Likely to Churn"

            elif churn_probability >= 0.40:
                risk_category = "Medium"
                prediction = "Moderate Churn Risk"

            else:
                risk_category = "Low"
                prediction = "Unlikely to Churn"

            st.subheader("Prediction Result")

            col1, col2 = st.columns(2)

            col1.metric(
                "Churn Probability",
                f"{churn_probability * 100:.2f}%"
            )

            col2.metric(
                "Risk Category",
                risk_category
            )

            st.write(f"**Prediction:** {prediction}")

            st.progress(float(churn_probability))

        except Exception as e:
            st.error(f"Prediction failed: {e}")
