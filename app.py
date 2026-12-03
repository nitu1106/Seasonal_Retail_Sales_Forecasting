
# ============================================================
# SEASONAL RETAIL SALES FORECASTING DASHBOARD
# Developed using Streamlit
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import os
import joblib

st.set_page_config(
    page_title="Retail Sales Forecasting",
    page_icon="📊",
    layout="wide"
)


st.title("📊 Seasonal Retail Sales Forecasting")
st.markdown(
    "An interactive dashboard for retail sales analysis, "
    "seasonal trends and sales forecasting."
)

st.divider()

@st.cache_data
def load_data():

    daily = pd.read_csv("output/daily_sales_features.csv")
    monthly = pd.read_csv("output/monthly_sales.csv")
    yearly = pd.read_csv("output/yearly_sales.csv")
    category = pd.read_csv("output/category_sales.csv")
    store = pd.read_csv("output/store_sales.csv")
    seasonal = pd.read_csv("output/seasonal_analysis.csv")
    weekday = pd.read_csv("output/weekday_sales.csv")
    promotion = pd.read_csv("output/promotion_analysis.csv")
    holiday = pd.read_csv("output/holiday_analysis.csv")
    predictions = pd.read_csv("output/model_predictions.csv")
    comparison = pd.read_csv("output/model_comparison.csv")
    cv_results = pd.read_csv("output/cv_results.csv")
    residuals = pd.read_csv("output/model_residuals.csv")

    daily['date'] = pd.to_datetime(daily['date'])
    predictions['Date'] = pd.to_datetime(predictions['Date'])

    return (
        daily, monthly, yearly, category, store,
        seasonal, weekday, promotion, holiday,
        predictions, comparison, cv_results, residuals
    )


required_files = [
    "daily_sales_features.csv",
    "monthly_sales.csv",
    "yearly_sales.csv",
    "category_sales.csv",
    "store_sales.csv",
    "seasonal_analysis.csv",
    "weekday_sales.csv",
    "promotion_analysis.csv",
    "holiday_analysis.csv",
    "model_predictions.csv",
    "model_comparison.csv",
    "cv_results.csv",
    "model_residuals.csv"
]

missing_files = [
    file for file in required_files
    if not os.path.exists(os.path.join("output", file))
]

if missing_files:

    st.error("Some project output files are missing:")

    for file in missing_files:
        st.write("- " + file)

    st.stop()


try:

    (
        daily, monthly, yearly, category, store,
        seasonal, weekday, promotion, holiday,
        predictions, comparison, cv_results, residuals
    ) = load_data()

except Exception as e:

    st.error(f"Error loading project data: {e}")
    st.stop()


st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Dashboard Page",
    [
        "Home",
        "Sales Analysis",
        "Seasonal Analysis",
        "Sales Forecasting",
        "Reports"
    ]
)


# ============================================================
# PAGE 1: HOME
# ============================================================

if page == "Home":

    st.header("🏠 Dashboard Overview")

    total_sales = daily['sales'].sum()

    average_sales = daily['sales'].mean()

    total_days = daily['date'].nunique()

    total_transactions = (
        daily['total_transactions'].sum()
        if 'total_transactions' in daily.columns else 0
    )

    # Display KPI cards

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Sales",
        f"{total_sales:,.0f}"
    )

    col2.metric(
        "Average Daily Sales",
        f"{average_sales:,.0f}"
    )

    col3.metric(
        "Total Transactions",
        f"{total_transactions:,.0f}"
    )

    col4.metric(
        "Total Days",
        f"{total_days:,}"
    )

    st.divider()

    # Daily sales trend

    st.subheader("Daily Sales Trend")

    fig = px.line(
        daily,
        x="date",
        y="sales",
        title="Daily Retail Sales"
    )

    st.plotly_chart(fig, use_container_width=True)

    # Monthly sales

    st.subheader("Monthly Sales Overview")

    st.dataframe(
        monthly,
        use_container_width=True
    )


# ============================================================
# PAGE 2: SALES ANALYSIS
# ============================================================

elif page == "Sales Analysis":

    st.header("📈 Retail Sales Analysis")

    # Monthly sales chart

    st.subheader("Monthly Sales")

    st.dataframe(monthly, use_container_width=True)

    # Find columns for chart
    monthly_date_column = next(
        (c for c in ['month', 'Month'] if c in monthly.columns),
        None
    )

    monthly_sales_column = next(
        (c for c in ['sales', 'Sales', 'total_sales']
         if c in monthly.columns),
        None
    )

    if monthly_date_column and monthly_sales_column:

        fig = px.bar(
            monthly,
            x=monthly_date_column,
            y=monthly_sales_column,
            title="Monthly Sales Comparison"
        )

        st.plotly_chart(fig, use_container_width=True)

    # Yearly sales

    st.subheader("Yearly Sales")

    st.dataframe(yearly, use_container_width=True)

    # Category sales

    st.subheader("Top Product Categories")

    category_sales_column = next(
        (c for c in ['sales', 'Sales', 'total_sales']
         if c in category.columns),
        None
    )

    category_name_column = next(
        (c for c in ['family', 'category', 'product_category']
         if c in category.columns),
        None
    )

    if category_sales_column and category_name_column:

        top_category = category.sort_values(
            category_sales_column,
            ascending=False
        ).head(10)

        fig = px.bar(
            top_category,
            x=category_name_column,
            y=category_sales_column,
            title="Top 10 Product Categories"
        )

        st.plotly_chart(fig, use_container_width=True)

    # Store analysis

    st.subheader("Store Sales Performance")

    st.dataframe(store, use_container_width=True)


# ============================================================
# PAGE 3: SEASONAL ANALYSIS
# ============================================================

elif page == "Seasonal Analysis":

    st.header("🌦️ Seasonal Sales Analysis")

    # Seasonal sales

    st.subheader("Sales by Season")

    st.dataframe(seasonal, use_container_width=True)

    season_column = next(
        (c for c in ['season', 'Season'] if c in seasonal.columns),
        None
    )

    season_sales_column = next(
        (c for c in ['sales', 'Sales', 'total_sales']
         if c in seasonal.columns),
        None
    )

    if season_column and season_sales_column:

        fig = px.bar(
            seasonal,
            x=season_column,
            y=season_sales_column,
            title="Seasonal Sales Comparison"
        )

        st.plotly_chart(fig, use_container_width=True)

    # Weekday analysis

    st.subheader("Weekday Sales Analysis")

    st.dataframe(weekday, use_container_width=True)

    # Promotion analysis

    st.subheader("Promotion Analysis")

    st.dataframe(promotion, use_container_width=True)

    # Holiday analysis

    st.subheader("Holiday Analysis")

    st.dataframe(holiday, use_container_width=True)


# ============================================================
# PAGE 4: SALES FORECASTING
# ============================================================

elif page == "Sales Forecasting":

    st.header("🔮 Sales Forecasting")

    st.subheader("Actual vs Predicted Sales")

    # Plot actual and predicted sales

    fig = px.line(
        predictions,
        x="Date",
        y=["Actual Sales", "Random Forest",
           "Gradient Boosting", "SARIMA"],
        title="Forecasting Model Comparison"
    )

    # Add Prophet if available

    if 'Prophet' in predictions.columns:

        for trace in px.line(
            predictions,
            x="Date",
            y="Prophet"
        ).data:

            fig.add_trace(trace)

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # Model performance

    st.subheader("Model Performance Comparison")

    st.dataframe(
        comparison,
        use_container_width=True
    )

    # Best model

    best_model = comparison.sort_values(
        by="RMSE",
        ascending=True
    ).iloc[0]

    st.success(
        f"Best Performing Model: {best_model['Model']}"
    )

    # RMSE chart

    fig = px.bar(
        comparison,
        x="Model",
        y="RMSE",
        title="RMSE Comparison of Forecasting Models"
    )

    st.plotly_chart(fig, use_container_width=True)

    # Cross validation

    st.subheader("Time Series Cross Validation")

    st.dataframe(
        cv_results,
        use_container_width=True
    )

    # Residual analysis

    st.subheader("Model Residual Analysis")

    st.dataframe(
        residuals,
        use_container_width=True
    )


# ============================================================
# PAGE 5: REPORTS
# ============================================================

elif page == "Reports":

    st.header("📥 Download Project Reports")

    report_files = {
        "Monthly Sales": "output/monthly_sales.csv",
        "Yearly Sales": "output/yearly_sales.csv",
        "Category Sales": "output/category_sales.csv",
        "Store Sales": "output/store_sales.csv",
        "Seasonal Analysis": "output/seasonal_analysis.csv",
        "Model Predictions": "output/model_predictions.csv",
        "Model Comparison": "output/model_comparison.csv",
        "Cross Validation": "output/cv_results.csv",
        "Model Residuals": "output/model_residuals.csv"
    }

    for report_name, file_path in report_files.items():

        if os.path.exists(file_path):

            with open(file_path, "rb") as file:

                st.download_button(
                    label=f"Download {report_name}",
                    data=file,
                    file_name=os.path.basename(file_path),
                    mime="text/csv"
                )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Seasonal Retail Sales Forecasting | "
    "Developed using Python, Machine Learning and Streamlit"
)
