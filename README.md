# AI-Based Smart Inventory System

An AI-powered inventory management dashboard that analyzes retail sales data, predicts product demand using Machine Learning, and provides inventory restocking recommendations.

## Features
- Retail sales data analysis
- Daily sales visualization
- Product demand prediction using Random Forest Regressor
- Current stock monitoring
- Low-stock alerts
- Restocking recommendations
- Model evaluation using MAE, RMSE, and R²
- Feature importance visualization
- Downloadable inventory reports

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- Random Forest Regressor
- Streamlit
- Plotly
- Joblib

## Project Structure
```text
AI-Based-Smart-Inventory-System/
├── dataset/
├── models/
├── pages/
│   └── evaluation.py
├── app.py
├── prepare_data.py
├── train_model.py
├── requirements.txt
└── README.md
```

## How to Run

1. Install the required packages:

```bash
pip install -r requirements.txt
```

2. Run the main dashboard:

```bash
streamlit run app.py
```

## Machine Learning Model

The project uses a Random Forest Regressor to estimate product demand based on historical sales patterns and time-related features.

Model performance is evaluated using:
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

## Project Status
Developed as an AI/ML portfolio project.
