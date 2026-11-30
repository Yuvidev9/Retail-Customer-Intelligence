
import logging
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import sys

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

# Get the main project folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Add project folder to Python path
sys.path.insert(0, str(BASE_DIR))

# Import application logger
from src.models.logger import logger

# Model paths
CHURN_MODEL_PATH = BASE_DIR / "models" / "churn_prediction_pipeline.pkl"
REPEAT_MODEL_PATH = BASE_DIR / "models" / "repeat_purchase_pipeline.pkl"

# Dataset path
SEGMENTATION_DATA_PATH = (
    BASE_DIR / "data" / "processed" / "customer_segmentation.csv"
)


# --------------------------------------------------
# 2. Load trained ML models
# --------------------------------------------------

@st.cache_resource
def load_churn_pipeline():
    return joblib.load(CHURN_MODEL_PATH)


@st.cache_resource
def load_repeat_pipeline():
    return joblib.load(REPEAT_MODEL_PATH)


# --------------------------------------------------
# 3. Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Retail Customer Intelligence",
    page_icon="🛒",
    layout="wide"
)

logger.info("Streamlit application started.")


# --------------------------------------------------
# 4. Sidebar navigation
# --------------------------------------------------

st.sidebar.title("🛒 Retail Intelligence")

st.sidebar.write("Navigate between project modules.")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Customer Churn Prediction",
        "Repeat Purchase Prediction",
        "Customer Segmentation"
    ]
)


# --------------------------------------------------
# 5. Home page
# --------------------------------------------------

if page == "Home":

    st.title("Retail Customer Intelligence System")

    st.write(
        "An ML-based system for customer segmentation, "
        "churn prediction, and repeat purchase prediction."
    )

    st.divider()

    st.subheader("Project Modules")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Customer Churn")
        st.write(
            "Identify customers who are likely to stop purchasing."
        )

    with col2:
        st.subheader("Repeat Purchase")
        st.write(
            "Predict whether customers are likely to purchase again."
        )

    with col3:
        st.subheader("Customer Segmentation")
        st.write(
            "Group customers based on their purchasing behaviour."
        )

    st.divider()

    st.info(
        "Select a module from the sidebar to explore customer insights."
    )


# --------------------------------------------------
# 6. Customer Churn Prediction
# --------------------------------------------------

elif page == "Customer Churn Prediction":

    st.title("Customer Churn Prediction")

    st.write(
        "Enter customer purchase details to predict whether "
        "the customer is likely to churn."
    )

    st.divider()

    # Customer input fields
    recency = st.number_input(
        "Recency (Days Since Last Purchase)",
        min_value=0,
        value=30
    )

    frequency = st.number_input(
        "Frequency (Number of Orders)",
        min_value=1,
        value=3
    )

    monetary = st.number_input(
        "Monetary (Total Customer Spending)",
        min_value=0.0,
        value=1000.0
    )

    if st.button("Predict Churn"):

        try:
            # Load the trained pipeline
            churn_pipeline = load_churn_pipeline()

            # Prepare input data
            input_data = pd.DataFrame({
                "Recency": [recency],
                "Frequency": [frequency],
                "Monetary": [monetary]
            })

            # Make prediction
            prediction = churn_pipeline.predict(input_data)

            # Record prediction in log file
            logger.info(
                "Customer churn prediction completed. "
                "Recency: %s, Frequency: %s, Monetary: %s, Prediction: %s",
                recency,
                frequency,
                monetary,
                prediction[0]
            )

            st.divider()
            st.subheader("Prediction Result")

            if prediction[0] == 1:
                st.error("Customer is likely to Churn.")

            else:
                st.success("Customer is likely to remain Active.")

        except Exception as error:
            logger.exception("Customer churn prediction failed.")
            st.error(f"Prediction Error: {error}")


# --------------------------------------------------
# 7. Repeat Purchase Prediction
# --------------------------------------------------

elif page == "Repeat Purchase Prediction":

    st.title("Repeat Purchase Prediction")

    st.write(
        "Predict whether a customer is likely to make "
        "two or more future purchases."
    )

    st.divider()

    # Customer input fields
    recency = st.number_input(
        "Recency (Days Since Last Purchase)",
        min_value=0,
        value=30,
        key="repeat_recency"
    )

    frequency = st.number_input(
        "Frequency (Number of Orders)",
        min_value=1,
        value=3,
        key="repeat_frequency"
    )

    monetary = st.number_input(
        "Monetary (Total Customer Spending)",
        min_value=0.0,
        value=1000.0,
        key="repeat_monetary"
    )

    if st.button("Predict Repeat Purchase"):

        try:
            # Load the trained pipeline
            repeat_pipeline = load_repeat_pipeline()

            # Calculate engineered features
            average_order_value = monetary / frequency

            purchase_intensity = frequency / (recency + 1)

            # Prepare input data
            input_data = pd.DataFrame({
                "Frequency": [frequency],
                "Monetary": [monetary],
                "Average_Order_Value": [average_order_value],
                "Purchase_Intensity": [purchase_intensity]
            })

            # Make prediction
            prediction = repeat_pipeline.predict(input_data)

            # Record prediction in log file
            logger.info(
                "Repeat purchase prediction completed. "
                "Recency: %s, Frequency: %s, Monetary: %s, Prediction: %s",
                recency,
                frequency,
                monetary,
                prediction[0]
            )

            st.divider()
            st.subheader("Prediction Result")

            if prediction[0] == 1:
                st.success(
                    "Customer is likely to make repeat purchases."
                )

            else:
                st.warning(
                    "Customer is less likely to make repeat purchases."
                )

        except Exception as error:
            logger.exception("Repeat purchase prediction failed.")
            st.error(f"Prediction Error: {error}")


# --------------------------------------------------
# 8. Customer Segmentation
# --------------------------------------------------

elif page == "Customer Segmentation":

    st.title("Customer Segmentation")

    st.write(
        "Explore customer groups created using the K-Means algorithm."
    )

    st.divider()

    try:
        # Load customer segmentation dataset
        segmentation_data = pd.read_csv(SEGMENTATION_DATA_PATH)

        # Display total customers
        total_customers = len(segmentation_data)

        total_clusters = segmentation_data["Cluster"].nunique()

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Total Customers", total_customers)

        with col2:
            st.metric("Total Clusters", total_clusters)

        st.divider()

        # Cluster distribution
        st.subheader("Customer Distribution by Cluster")

        cluster_counts = (
            segmentation_data["Cluster"]
            .value_counts()
            .sort_index()
        )

        st.bar_chart(cluster_counts)

        st.divider()

        # Cluster selection
        st.subheader("Explore Customer Groups")

        cluster_options = sorted(
            segmentation_data["Cluster"].unique()
        )

        selected_cluster = st.selectbox(
            "Select a Customer Cluster",
            cluster_options
        )

        filtered_data = segmentation_data[
            segmentation_data["Cluster"] == selected_cluster
        ]

        st.write(
            f"Customers in Cluster {selected_cluster}: "
            f"{len(filtered_data)}"
        )

        st.dataframe(
            filtered_data,
            use_container_width=True
        )

        st.divider()

        # Average RFM values
        st.subheader("Average Customer Behaviour by Cluster")

        cluster_summary = (
            segmentation_data
            .groupby("Cluster")[
                ["Recency", "Frequency", "Monetary"]
            ]
            .mean()
            .round(2)
        )

        st.dataframe(cluster_summary)

        # Download customer segmentation results
        csv_data = segmentation_data.to_csv(index=False)

        st.download_button(
            label="Download Customer Segmentation CSV",
            data=csv_data,
            file_name="customer_segmentation_results.csv",
            mime="text/csv"
        )

    except Exception as error:
        logger.exception("Customer segmentation page failed.")
        st.error(f"Unable to load segmentation data: {error}")


# --------------------------------------------------
# 9. Footer
# --------------------------------------------------

st.sidebar.divider()

st.sidebar.caption(
    "Retail Customer Intelligence System | Machine Learning Project"
)
