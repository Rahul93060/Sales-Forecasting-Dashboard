import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt


# Page Configuration
st.set_page_config(
    page_title="Sales Forecasting Dashboard",
    layout="wide"
)

 
# Load Dataset
 
@st.cache_data
def load_data():
    df = pd.read_csv("train.csv")

    df["Order Date"] = pd.to_datetime(
        df["Order Date"],
        dayfirst=True
    )

    return df

df = load_data()

  
# Sidebar Navigation
   
st.sidebar.title("Navigation")

page = st.sidebar.selectbox(
    "Select Page",
    [
        "Sales Overview Dashboard",
        "Forecast Explorer",
        "Anomaly Report",
        "Product Demand Segments"
    ]
)



# PAGE 1 : SALES OVERVIEW DASHBOARD

if page == "Sales Overview Dashboard":

    st.title("📊 Sales Overview Dashboard")
    st.markdown("---")

    # Total Sales by Year
   
    st.subheader("Total Sales by Year")

    yearly_sales = (
        df.groupby(df["Order Date"].dt.year)["Sales"]
        .sum()
    )

    fig, ax = plt.subplots(figsize=(8,5))

    ax.bar(
        yearly_sales.index.astype(str),
        yearly_sales.values,
        color="steelblue"
    )

    ax.set_xlabel("Year")
    ax.set_ylabel("Sales")
    ax.set_title("Year-wise Sales")

    st.pyplot(fig)

    # Monthly Sales Trend

    st.subheader("Monthly Sales Trend")

    monthly_sales = (
        df.groupby(
            pd.Grouper(
                key="Order Date",
                freq="ME"
            )
        )["Sales"]
        .sum()
    )

    fig, ax = plt.subplots(figsize=(12,5))

    ax.plot(
        monthly_sales.index,
        monthly_sales.values,
        marker="o",
        linewidth=2,
        color="green"
    )

    ax.set_title("Monthly Sales Trend")
    ax.set_xlabel("Month")
    ax.set_ylabel("Sales")
    ax.grid(True)

    st.pyplot(fig)

   
    # Interactive Filters
   
    st.subheader("Sales by Region and Category")

    col1, col2 = st.columns(2)

    with col1:
        selected_region = st.selectbox(
            "Select Region",
            sorted(df["Region"].unique())
        )

    with col2:
        selected_category = st.selectbox(
            "Select Category",
            sorted(df["Category"].unique())
        )

    filtered_df = df[
        (df["Region"] == selected_region) &
        (df["Category"] == selected_category)
    ]

   
    # Summary Metrics
  
    st.subheader("Sales Summary")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "Total Sales",
            f"${filtered_df['Sales'].sum():,.2f}"
        )

    with c2:
        st.metric(
            "Total Orders",
            filtered_df["Order ID"].nunique()
        )

    with c3:
        st.metric(
            "Average Sales",
            f"${filtered_df['Sales'].mean():,.2f}"
        )

    
    # Sales by Sub-Category
   
    st.subheader("Sales by Sub-Category")

    subcategory_sales = (
        filtered_df.groupby("Sub-Category")["Sales"]
        .sum()
        .sort_values()
    )

    fig, ax = plt.subplots(figsize=(10,5))

    ax.barh(
        subcategory_sales.index,
        subcategory_sales.values,
        color="orange"
    )

    ax.set_xlabel("Sales")
    ax.set_ylabel("Sub-Category")
    ax.set_title("Sales by Sub-Category")

    st.pyplot(fig)

    
    # Filtered Dataset
              
    st.subheader("Filtered Sales Records")

    st.dataframe(filtered_df)

    st.markdown("---")

    st.success(
        "This dashboard provides an overview of yearly sales, monthly trends, and interactive analysis by region and category."
    )

   
# Remaining Pages (To Be Implemented)
   
elif page == "Forecast Explorer":
    st.title("📈 Forecast Explorer")
    st.markdown("---")

    # Load Forecast Data
    forecast_df = pd.read_csv("forecast_results.csv")

    # Model Metrics
    xgb_mae = 15110.78    # Replace with your MAE
    xgb_rmse = 	19239.17      # Replace with your RMSE

    st.subheader("Forecast Settings")

    forecast_type = st.selectbox(
        "Forecast Type",
        ["Category", "Region"]
    )

    if forecast_type == "Category":

        selected = st.selectbox(
            "Select Category",
            [
                "Furniture",
                "Technology",
                "Office Supplies"
            ]
        )

    else:

        selected = st.selectbox(
            "Select Region",
            [
                "West Region",
                "East Region"
            ]
        )

    months = st.slider(
        "Forecast Horizon (Months)",
        min_value=1,
        max_value=3,
        value=3
    )

    forecast_data = forecast_df.iloc[:months]

    st.subheader("Forecast Chart")

    fig, ax = plt.subplots(figsize=(10,5))

    ax.plot(
        forecast_data["Month"],
        forecast_data[selected],
        marker="o",
        linewidth=2,
        color="blue"
    )

    ax.set_title(f"{selected} Sales Forecast")

    ax.set_xlabel("Month")

    ax.set_ylabel("Forecast Sales")

    ax.grid(True)

    st.pyplot(fig)

    st.subheader("Forecast Table")

    table = forecast_data[
        [
            "Month",
            selected
        ]
    ]

    table.columns = [
        "Month",
        "Forecast Sales"
    ]

    st.dataframe(
        table,
        use_container_width=True
    )

    st.subheader("Model Performance")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "MAE",
            round(xgb_mae,2)
        )

    with col2:

        st.metric(
            "RMSE",
            round(xgb_rmse,2)
        )

    st.success(
        "Forecast generated using the XGBoost model."
    )
        

elif page == "Anomaly Report":
    st.title("🚨 Anomaly Report")
    st.markdown("---")

    # Load complete dataset
    sales_df = df.copy()

    # Weekly Sales
    weekly_sales = (
        sales_df.groupby(
            pd.Grouper(
                key="Order Date",
                freq="W"
            )
        )["Sales"]
        .sum()
        .reset_index()
    )

    # Load anomaly report
    anomaly_df = pd.read_csv("anomaly_report.csv")

    anomaly_df["Order Date"] = pd.to_datetime(
        anomaly_df["Order Date"]
    )

    st.subheader("Weekly Sales with Detected Anomalies")

    fig, ax = plt.subplots(figsize=(12,6))

    ax.plot(
        weekly_sales["Order Date"],
        weekly_sales["Sales"],
        color="blue",
        linewidth=2,
        label="Weekly Sales"
    )

    ax.scatter(
        anomaly_df["Order Date"],
        anomaly_df["Sales"],
        color="red",
        s=100,
        marker="o",
        label="Anomaly"
    )

    ax.set_title("Weekly Sales Anomaly Detection")

    ax.set_xlabel("Date")

    ax.set_ylabel("Sales")

    ax.legend()

    ax.grid(True)

    st.pyplot(fig)

    st.subheader("Detected Anomalies")

    anomaly_table = anomaly_df[
        [
            "Order Date",
            "Sales"
        ]
    ]

    anomaly_table.columns = [
        "Anomaly Date",
        "Sales"
    ]

    st.dataframe(
        anomaly_table,
        use_container_width=True
    )

    st.metric(
        "Total Anomalies",
        len(anomaly_table)
    )

    st.markdown("### Business Interpretation")

    st.info(
        """
        The highlighted weeks represent unusual sales behavior detected
        using the Isolation Forest algorithm.

        Possible business reasons include:

        • Festival or holiday sales

        • Promotional campaigns

        • Clearance offers

        • Unexpected increase in customer demand

        • Supply chain disruptions
        """
    )

   
# PAGE 4 : PRODUCT DEMAND SEGMENTS


elif page == "Product Demand Segments":

    st.title("📦 Product Demand Segments")
    st.markdown("---")

    cluster_df = pd.read_csv("cluster_data.csv")

    st.subheader("Product Demand Clusters")

    fig, ax = plt.subplots(figsize=(10,6))

    colors = ["red", "blue", "green", "orange"]

    for cluster in sorted(cluster_df["Cluster"].unique()):

        temp = cluster_df[
            cluster_df["Cluster"] == cluster
        ]

        ax.scatter(
            temp["PCA1"],
            temp["PCA2"],
            s=120,
            label=f"Cluster {cluster}"
        )

        for _, row in temp.iterrows():

            ax.text(
                row["PCA1"],
                row["PCA2"],
                row["Sub-Category"],
                fontsize=8
            )

    ax.set_title("Product Demand Segments")

    ax.set_xlabel("Principal Component 1")

    ax.set_ylabel("Principal Component 2")

    ax.legend()

    ax.grid(True)

    st.pyplot(fig)

    st.subheader("Cluster Details")

    st.dataframe(
        cluster_df[
            [
                "Sub-Category",
                "Cluster Name"
            ]
        ],
        use_container_width=True
    )

    st.subheader("Customers in Each Cluster")

    cluster_count = (
        cluster_df["Cluster Name"]
        .value_counts()
        .reset_index()
    )

    cluster_count.columns = [
        "Cluster",
        "Number of Products"
    ]

    st.dataframe(
        cluster_count,
        use_container_width=True
    )

    st.subheader("Recommended Stocking Strategy")

    st.success("""

🟢 High Volume, Stable Demand

Maintain higher inventory because these products sell consistently.


🟡 Growing Demand

Gradually increase stock levels and monitor future demand.


🟠 Low Volume, High Volatility

Maintain limited inventory and review stock frequently.


🔴 Declining Demand

Reduce stock levels and use promotional offers to clear inventory.

""")