
import pandas as pd
import os

print("Starting data cleaning...")

# Load original dataset
df = pd.read_csv("dataset/Online_Retail.csv", encoding="latin1")

print("Original dataset:", df.shape)

# Remove missing product information
df = df.dropna(subset=["StockCode", "Description"])

# Convert date column
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
df = df.dropna(subset=["InvoiceDate"])

# Remove cancelled invoices
df = df[~df["InvoiceNo"].str.startswith("C", na=False)]

# Keep positive sales
df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)].copy()

# Calculate revenue
df["Revenue"] = df["Quantity"] * df["UnitPrice"]

# Extract date
df["Date"] = df["InvoiceDate"].dt.date

# Group product sales by date
daily_sales = df.groupby(
    ["Date", "StockCode", "Description"],
    as_index=False
).agg(
    Total_Quantity=("Quantity", "sum"),
    Total_Revenue=("Revenue", "sum")
)

# Save cleaned dataset
os.makedirs("dataset", exist_ok=True)
daily_sales.to_csv("dataset/cleaned_daily_sales.csv", index=False)

print("\nDATA CLEANING COMPLETED!")
print("Cleaned dataset shape:", daily_sales.shape)
print(daily_sales.head())
print("\nCleaned file saved successfully!")
