
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# ==============================
# PAGE CONFIGURATION
# ==============================

st.set_page_config(
    page_title="AI-Based Smart Inventory System",
    page_icon="📦",
    layout="wide"
)

# Custom styling
st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
h1 {
    color: #17365D;
}
</style>
""", unsafe_allow_html=True)

# ==============================
# MAIN TITLE
# ==============================

st.title("📦 AI-Based Smart Inventory System")

st.write(
    "An intelligent system for sales analysis, "
    "demand prediction and inventory management."
)

st.divider()

# ==============================
# LOAD DATA AND MODEL
# ==============================

df = pd.read_csv("dataset/cleaned_daily_sales.csv")
df["Date"] = pd.to_datetime(df["Date"])

model = joblib.load("models/demand_model.pkl")
features = joblib.load("models/model_features.pkl")
top_products = joblib.load("models/top_products.pkl")

# ==============================
# SIDEBAR
# ==============================

st.sidebar.title("⚙️ Dashboard Controls")

product = st.sidebar.selectbox(
    "Select Product",
    top_products
)

st.sidebar.info(
    "Select a product to view its sales, "
    "predicted demand and stock information."
)

# ==============================
# PRODUCT INFORMATION
# ==============================

product_data = df[df["StockCode"] == product].copy()

description = product_data["Description"].mode()

product_name = (
    description.iloc[0] if not description.empty else "Unknown"
)

st.subheader(f"Product: {product_name}")
st.caption(f"Product Code: {product}")

# ==============================
# SALES OVERVIEW
# ==============================

total_sales = int(product_data["Total_Quantity"].sum())
total_revenue = product_data["Total_Revenue"].sum()
sales_records = len(product_data)

st.subheader("📊 Sales Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Units Sold", f"{total_sales:,}")
col2.metric("Total Revenue", f"£{total_revenue:,.2f}")
col3.metric("Sales Records", f"{sales_records:,}")

st.divider()

# ==============================
# DAILY SALES CHART
# ==============================

st.subheader("📈 Daily Product Sales")

chart_data = (
    product_data.groupby("Date")["Total_Quantity"]
    .sum()
    .reset_index()
)

fig = px.line(
    chart_data,
    x="Date",
    y="Total_Quantity",
    title="Daily Sales Trend",
    markers=True
)

fig.update_layout(
    xaxis_title="Date",
    yaxis_title="Quantity Sold",
    template="plotly_white"
)

st.plotly_chart(fig, use_container_width=True)

st.divider()

# ==============================
# AI DEMAND PREDICTION
# ==============================

st.subheader("🤖 AI Demand Prediction")

latest_date = df["Date"].max()

history = (
    product_data.groupby("Date")["Total_Quantity"]
    .sum()
    .reindex(
        pd.date_range(
            start=latest_date - pd.Timedelta(days=6),
            end=latest_date,
            freq="D"
        ),
        fill_value=0
    )
)

previous_day = history.iloc[-1]
previous_week = history.iloc[-7]
average_7_days = history.mean()

prediction_input = pd.DataFrame([{
    "Day": (latest_date + pd.Timedelta(days=1)).day,
    "Month": (latest_date + pd.Timedelta(days=1)).month,
    "DayOfWeek": (latest_date + pd.Timedelta(days=1)).dayofweek,
    "Previous_Day": previous_day,
    "Previous_Week": previous_week,
    "Average_7_Days": average_7_days
}])[features]

prediction = max(
    0,
    float(model.predict(prediction_input)[0])
)

st.metric(
    "Estimated Demand for Next Day",
    f"{prediction:.0f} units"
)

st.caption(
    "This is an estimate based on historical sales, "
    "not a guaranteed forecast."
)

st.divider()

# ==============================
# SMART STOCK MANAGEMENT
# ==============================

st.subheader("📦 Smart Stock Management")

current_stock = st.number_input(
    "Enter Current Available Stock",
    min_value=0,
    value=100,
    step=10
)

safety_stock = prediction * 0.20
recommended_stock = prediction + safety_stock

restock_quantity = max(
    0,
    round(recommended_stock - current_stock)
)

col1, col2, col3 = st.columns(3)

col1.metric("Current Stock", f"{current_stock} units")
col2.metric("Expected Demand", f"{prediction:.0f} units")
col3.metric("Recommended Stock", f"{recommended_stock:.0f} units")

if current_stock < prediction:
    st.error(
        "⚠️ LOW STOCK ALERT: Available stock may not meet expected demand!"
    )
elif current_stock < recommended_stock:
    st.warning(
        "⚠️ Stock can meet expected demand, "
        "but the safety buffer is low."
    )
else:
    st.success(
        "✅ Stock level is sufficient for expected demand "
        "and safety buffer."
    )

st.subheader("🛒 Restocking Recommendation")

if restock_quantity > 0:
    st.info(
        f"Suggested additional stock: {restock_quantity} units"
    )
else:
    st.success("No additional stock is suggested right now.")

# Inventory comparison chart
inventory_chart = pd.DataFrame({
    "Category": [
        "Current Stock",
        "Expected Demand",
        "Recommended Stock"
    ],
    "Quantity": [
        current_stock,
        prediction,
        recommended_stock
    ]
})

fig2 = px.bar(
    inventory_chart,
    x="Category",
    y="Quantity",
    title="Inventory Level Comparison",
    text_auto=".0f",
    color="Category"
)

fig2.update_layout(
    template="plotly_white",
    showlegend=False
)

st.plotly_chart(fig2, use_container_width=True)

st.divider()

# ==============================
# PRODUCT COMPARISON
# ==============================

st.subheader("📊 Top 10 Products Comparison")

comparison_data = (
    df.groupby("StockCode", as_index=False)
    .agg(
        Total_Quantity=("Total_Quantity", "sum"),
        Total_Revenue=("Total_Revenue", "sum")
    )
    .sort_values("Total_Quantity", ascending=False)
    .head(10)
)

comparison_data["StockCode"] = comparison_data["StockCode"].astype(str)

fig3 = px.bar(
    comparison_data,
    x="StockCode",
    y="Total_Quantity",
    title="Top 10 Best-Selling Products",
    text_auto=".0f",
    color="Total_Quantity",
    labels={
        "StockCode": "Product Code",
        "Total_Quantity": "Units Sold"
    }
)

fig3.update_layout(template="plotly_white")

st.plotly_chart(fig3, use_container_width=True)

st.dataframe(
    comparison_data,
    use_container_width=True
)

st.divider()

# ==============================
# DOWNLOAD INVENTORY REPORT
# ==============================

st.subheader("📥 Download Inventory Report")

report = pd.DataFrame({
    "Product Code": [product],
    "Product Name": [product_name],
    "Total Units Sold": [total_sales],
    "Total Revenue": [total_revenue],
    "Predicted Demand": [round(prediction, 2)],
    "Current Stock": [current_stock],
    "Recommended Stock": [round(recommended_stock, 2)],
    "Suggested Restock Quantity": [restock_quantity]
})

csv_file = report.to_csv(index=False).encode("utf-8")

st.download_button(
    label="⬇️ Download Inventory Report",
    data=csv_file,
    file_name="inventory_report.csv",
    mime="text/csv"
)

st.success("Your inventory report is ready!")

# ==============================
# FOOTER
# ==============================

st.divider()

st.success(
    "🎉 Smart Inventory Dashboard is running successfully!"
)

st.caption(
    "Developed using Python, Pandas, Scikit-learn, "
    "Random Forest, Plotly and Streamlit."
)
