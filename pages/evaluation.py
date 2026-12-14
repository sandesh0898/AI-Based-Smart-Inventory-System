
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import train_test_split

st.set_page_config(
    page_title="Model Evaluation",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Machine Learning Model Evaluation")
st.write("Evaluate the performance of the Random Forest demand prediction model.")

# Load dataset
df = pd.read_csv("dataset/cleaned_daily_sales.csv")
df["Date"] = pd.to_datetime(df["Date"])

model = joblib.load("models/demand_model.pkl")
features = joblib.load("models/model_features.pkl")
top_products = joblib.load("models/top_products.pkl")

# Prepare data
data = []

for product in top_products:
    product_data = df[df["StockCode"] == product].copy()

    sales = product_data.groupby("Date")["Total_Quantity"].sum()

    dates = pd.date_range(
        start=df["Date"].min(),
        end=df["Date"].max(),
        freq="D"
    )

    sales = sales.reindex(dates, fill_value=0)

    temp = pd.DataFrame({
        "Date": dates,
        "Quantity": sales.values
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

final_data = pd.concat(data, ignore_index=True)

X = final_data[features]
y = final_data["Quantity"]

# Use the same chronological split as training
unique_dates = sorted(final_data["Date"].unique())
split_date = unique_dates[int(len(unique_dates) * 0.8)]

train_mask = final_data["Date"] < split_date

X_test = X[~train_mask]
y_test = y[~train_mask]

# Predict
predictions = model.predict(X_test)

# Calculate metrics
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

st.divider()

# Display metrics
col1, col2, col3 = st.columns(3)

col1.metric("Mean Absolute Error", f"{mae:.2f}")
col2.metric("Root Mean Squared Error", f"{rmse:.2f}")
col3.metric("R² Score", f"{r2:.3f}")

st.info(
    "MAE and RMSE measure prediction errors. "
    "R² measures how much variation the model explains."
)

st.divider()

# Actual vs Predicted
st.subheader("Actual vs Predicted Demand")

comparison = pd.DataFrame({
    "Actual Demand": y_test.values,
    "Predicted Demand": predictions
})

fig = px.scatter(
    comparison,
    x="Actual Demand",
    y="Predicted Demand",
    title="Actual vs Predicted Sales",
    opacity=0.6
)

st.plotly_chart(fig, use_container_width=True)

# Feature importance
st.divider()

st.subheader("Feature Importance")

importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
}).sort_values("Importance", ascending=False)

fig2 = px.bar(
    importance,
    x="Importance",
    y="Feature",
    orientation="h",
    title="Features Influencing Demand Prediction"
)

st.plotly_chart(fig2, use_container_width=True)

st.dataframe(importance, use_container_width=True)

st.success("Model evaluation completed!")
