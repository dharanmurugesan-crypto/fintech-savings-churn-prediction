
import pandas as pd
from sqlalchemy import create_engine, URL
from getpass import getpass

# 1. Read the cleaned dataset
df = pd.read_csv("dataset/fintech_savings_cleaned.csv")

print("Dataset loaded:", df.shape)

# 2. Enter PostgreSQL connection details
username = input("PostgreSQL username: ")
password = getpass("PostgreSQL password: ")

connection_url = URL.create(
    drivername="postgresql+psycopg2",
    username=username,
    password=password,
    host="localhost",
    port=5432,
    database="finetech_churn"
)

# 3. Connect to PostgreSQL
engine = create_engine(connection_url)

# 4. Upload data into the existing table
df.to_sql(
    "customers",
    engine,
    if_exists="append",
    index=False,
    chunksize=1000,
    method="multi"
)

# 5. Verify uploaded records
with engine.connect() as connection:
    result = connection.exec_driver_sql(
        "SELECT COUNT(*) FROM customers"
    )
    print("Total records in PostgreSQL:", result.scalar())

print("Data uploaded successfully!")
