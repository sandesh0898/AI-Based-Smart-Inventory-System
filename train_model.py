
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

print("Loading cleaned sales data...")

df = pd.read_csv("dataset/cleaned_daily_sales.csv")
df["Date"] = pd.to_datetime(df["Date"])

# Select the 10 products with the highest sales
top_products = (
    df.groupby("StockCode")["Total_Quantity"]
    .sum()
    .nlargest(10)
    .index
)

data = []

for product in top_products:
    product_data = df[df["StockCode"] == product].copy()

    product_data = product_data.groupby("Date")["Total_Quantity"].sum()

    dates = pd.date_range(
        start=df["Date"].min(),
        end=df["Date"].max(),
        freq="D"
    )

    product_data = product_data.reindex(dates, fill_value=0)

    temp = pd.DataFrame({
        "Date": dates,
        "Quantity": product_data.values,
        "StockCode": product
    })

    temp["Day"] = temp["Date"].dt.day
    temp["Month"] = temp["Date"].dt.month
    temp["DayOfWeek"] = temp["Date"].dt.dayofweek

    temp["Previous_Day"] = temp["Quantity"].shift(1)
    temp["Previous_Week"] = temp["Quantity"].shift(7)

    temp["Average_7_Days"] = (
        temp["Quantity"].shift(1).rolling(7).mean()
    )

    temp = temp.dropna()
    data.append(temp)

# Combine all products
final_data = pd.concat(data, ignore_index=True)

features = [
    "Day",
    "Month",
    "DayOfWeek",
    "Previous_Day",
    "Previous_Week",
    "Average_7_Days"
]

X = final_data[features]
y = final_data["Quantity"]

# Split data by date to test on later dates
unique_dates = sorted(final_data["Date"].unique())
split_date = unique_dates[int(len(unique_dates) * 0.8)]

train_mask = final_data["Date"] < split_date

X_train = X[train_mask]
X_test = X[~train_mask]

y_train = y[train_mask]
y_test = y[~train_mask]

print("Training the model...")

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Evaluate the model
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))

print("\nMODEL TRAINING COMPLETED!")
print("Mean Absolute Error:", round(mae, 2))
print("Root Mean Squared Error:", round(rmse, 2))

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/demand_model.pkl")
joblib.dump(features, "models/model_features.pkl")
joblib.dump(list(top_products), "models/top_products.pkl")

print("\nModel saved successfully in the models folder!")
