
import streamlit as st
import pandas as pd
import os

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Food Order Behaviour Analysis",
    page_icon="🍔",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.title("🍔 Online Food Order Behaviour Analysis")
st.subheader("Data Mining and Data Wrangling Project")

st.markdown("""
This dashboard analyses online food ordering behaviour using
customer segmentation, market basket analysis, anomaly detection
and machine learning-based order status prediction.
""")

# --------------------------------------------------
# LOAD PROJECT DATA
# --------------------------------------------------

try:
    df = pd.read_csv(
        os.path.join(BASE_DIR, "food_order_analysis_results.csv")
    )
    customers = pd.read_csv(
        os.path.join(BASE_DIR, "customer_segmentation_results.csv")
    )
    anomalies = pd.read_csv(
        os.path.join(BASE_DIR, "anomaly_detection_results.csv")
    )
    frequent = pd.read_csv(
        os.path.join(BASE_DIR, "frequent_food_combinations.csv")
    )
    rules = pd.read_csv(
        os.path.join(BASE_DIR, "food_association_rules.csv")
    )

except Exception as e:
    st.error(f"Could not load project data: {e}")
    st.stop()

# --------------------------------------------------
# MACHINE LEARNING MODEL
# --------------------------------------------------

FEATURES = [
    "subtotal",
    "delivery_fee",
    "tip",
    "item_count",
    "estimated_delivery_min",
    "order_hour",
    "is_weekend"
]

@st.cache_resource
def train_order_model(csv_path):

    training_df = pd.read_csv(csv_path)

    X = training_df[FEATURES].copy()

    # Convert weekend values to numeric
    X["is_weekend"] = X["is_weekend"].replace({
        True: 1,
        False: 0,
        "True": 1,
        "False": 0,
        "Yes": 1,
        "No": 0
    })

    for column in FEATURES:
        X[column] = pd.to_numeric(X[column], errors="coerce")

    y = training_df["status"].astype(str).str.lower().str.strip()

    valid = y.isin(["delivered", "cancelled"])
    X = X.loc[valid]
    y = y.loc[valid]

    if y.nunique() < 2:
        raise ValueError("The dataset must contain both delivered and cancelled orders.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced"
        )
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy


try:
    model, model_accuracy = train_order_model(
        os.path.join(BASE_DIR, "food_order_analysis_results.csv")
    )
except Exception as e:
    st.error(f"Model training failed: {e}")
    st.stop()

# --------------------------------------------------
# ORDER STATUS PREDICTION
# --------------------------------------------------

st.divider()
st.header("🤖 Machine Learning: Order Status Prediction")

st.write(
    "Enter the details of a new food order. "
    "The trained Random Forest model will predict whether "
    "the order is likely to be delivered or cancelled."
)

with st.expander("How does this prediction work?"):
    st.write("""
    The model learns patterns from the existing food-order dataset.
    It uses order amount, delivery fee, tip, number of items,
    estimated delivery time, order hour and weekend information.

    The model does not use information that becomes available only
    after an order is completed, such as actual delivery time or rating.
    """)

with st.form("order_prediction_form"):

    st.subheader("Enter New Order Details")

    col1, col2 = st.columns(2)

    with col1:
        subtotal = st.number_input(
            "Order Subtotal",
            min_value=0.0,
            value=250.0,
            step=10.0
        )

        delivery_fee = st.number_input(
            "Delivery Fee",
            min_value=0.0,
            value=30.0,
            step=5.0
        )

        tip = st.number_input(
            "Tip Amount",
            min_value=0.0,
            value=20.0,
            step=5.0
        )

        item_count = st.number_input(
            "Number of Food Items",
            min_value=1,
            value=2,
            step=1
        )

    with col2:
        estimated_delivery_min = st.number_input(
            "Estimated Delivery Time (minutes)",
            min_value=1,
            value=35,
            step=5
        )

        order_hour = st.slider(
            "Order Hour",
            min_value=0,
            max_value=23,
            value=13
        )

        weekend_choice = st.selectbox(
            "Is it a Weekend?",
            ["No", "Yes"]
        )

    predict_button = st.form_submit_button(
        "🔍 Predict Order Status",
        use_container_width=True
    )

if predict_button:

    new_order = pd.DataFrame([{
        "subtotal": subtotal,
        "delivery_fee": delivery_fee,
        "tip": tip,
        "item_count": item_count,
        "estimated_delivery_min": estimated_delivery_min,
        "order_hour": order_hour,
        "is_weekend": 1 if weekend_choice == "Yes" else 0
    }])

    predicted_status = model.predict(new_order)[0]
    probabilities = model.predict_proba(new_order)[0]
    classes = model[-1].classes_

    st.subheader("Prediction Result")

    if predicted_status == "delivered":
        st.success("Predicted Order Status: DELIVERED")
    else:
        st.warning("Predicted Order Status: CANCELLED")

    probability_data = pd.DataFrame({
        "Order Status": classes,
        "Predicted Probability (%)": probabilities * 100
    })

    st.write("Prediction probabilities:")
    st.dataframe(
        probability_data.style.format({
            "Predicted Probability (%)": "{:.2f}%"
        }),
        use_container_width=True
    )

    st.caption(
        "These are model estimates based on your synthetic training dataset, "
        "not guaranteed real-world outcomes."
    )

with st.expander("View Model Evaluation"):
    st.metric(
        "Test Dataset Accuracy",
        f"{model_accuracy * 100:.2f}%"
    )
    st.caption(
        "Accuracy is measured on a held-out portion of the dataset. "
        "It does not establish real-world predictive performance."
    )

# --------------------------------------------------
# DASHBOARD SIDEBAR OPTIONS
# --------------------------------------------------

st.sidebar.title("📊 Dashboard Options")
st.sidebar.write("Select the sections you want to display.")

show_overview = st.sidebar.checkbox("Project Overview", value=True)
show_order_status = st.sidebar.checkbox("Order Status Distribution", value=True)
show_segmentation = st.sidebar.checkbox("Customer Segmentation", value=True)
show_spending = st.sidebar.checkbox("Spending Analysis", value=True)
show_market_basket = st.sidebar.checkbox("Market Basket Analysis", value=True)
show_rules = st.sidebar.checkbox("Food Association Rules", value=True)
show_anomaly = st.sidebar.checkbox("Anomaly Detection", value=True)

# --------------------------------------------------
# PROJECT OVERVIEW
# --------------------------------------------------

if show_overview:
    st.header("📊 Project Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Orders", len(df))
    col2.metric("Total Customers", df["customer_id"].nunique())
    col3.metric("Delivered Orders", (df["status"] == "delivered").sum())
    col4.metric("Cancelled Orders", (df["status"] == "cancelled").sum())

    st.divider()

# --------------------------------------------------
# ORDER STATUS
# --------------------------------------------------

if show_order_status:
    st.header("📦 Order Status Distribution")
    st.bar_chart(df["status"].value_counts())

# --------------------------------------------------
# CUSTOMER SEGMENTATION
# --------------------------------------------------

if show_segmentation:
    st.header("👥 Customer Segmentation")
    st.write("Customers grouped using the K-Means clustering algorithm.")
    st.bar_chart(
        customers["customer_cluster"].value_counts().sort_index()
    )

# --------------------------------------------------
# SPENDING ANALYSIS
# --------------------------------------------------

if show_spending:
    st.header("💰 Order Spending Analysis")
    st.line_chart(df["total"].dropna().reset_index(drop=True))

# --------------------------------------------------
# MARKET BASKET ANALYSIS
# --------------------------------------------------

if show_market_basket:
    st.header("🍕 Frequently Ordered Food Combinations")
    st.dataframe(
        frequent.sort_values("support", ascending=False).head(15),
        use_container_width=True
    )

# --------------------------------------------------
# ASSOCIATION RULES
# --------------------------------------------------

if show_rules:
    st.header("🔗 Food Association Rules")
    st.dataframe(rules, use_container_width=True)

# --------------------------------------------------
# ANOMALY DETECTION
# --------------------------------------------------

if show_anomaly:
    st.header("🚨 Anomaly Detection")
    st.write(
        "Potentially unusual orders identified using Isolation Forest."
    )

    anomaly_count = (
        anomalies["anomaly_status"] == "Anomalous Order"
    ).sum()

    st.metric("Potentially Anomalous Orders", int(anomaly_count))

    st.dataframe(
        anomalies[
            anomalies["anomaly_status"] == "Anomalous Order"
        ],
        use_container_width=True
    )

st.success("Dashboard data loaded successfully!")
st.caption("Academic prototype using a synthetic food-order dataset.")
