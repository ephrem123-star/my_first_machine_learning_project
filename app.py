import streamlit as st
import pandas as pd
import joblib
import os

# PAGE CONFIGURATION
st.set_page_config(
    page_title="BigMart Sales Prediction",
    page_icon="🛒",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "bigmart_model.pkl")
OUTLET_ID_ENCODER_PATH = os.path.join(BASE_DIR, "encoder_outlet_identifier.pkl")
OUTLET_TYPE_ENCODER_PATH = os.path.join(BASE_DIR, "encoder_Outlet_Type.pkl")


# LOAD MODEL AND ENCODERS
@st.cache_resource
def load_resources():
    model = joblib.load(MODEL_PATH)
    outlet_id_encoder = joblib.load(OUTLET_ID_ENCODER_PATH)
    outlet_type_encoder = joblib.load(OUTLET_TYPE_ENCODER_PATH)
    return model, outlet_id_encoder, outlet_type_encoder


try:
    model, le_outlet_id, le_outlet_type = load_resources()
except Exception as e:
    st.error(f"Unable to load model files: {e}")
    st.stop()


# CUSTOM DESIGN
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #101827, #172b3f, #203b50);
    color: white;
}

h1, h2, h3 {
    color: #ffffff !important;
}

p, label {
    color: #e5edf5;
}

div[data-testid="stMetric"] {
    background-color: rgba(255,255,255,0.10);
    padding: 18px;
    border-radius: 12px;
    border: 1px solid rgba(255,255,255,0.15);
}

.stButton > button {
    background-color: #168aad;
    color: white;
    border-radius: 8px;
    font-weight: bold;
}

hr {
    border-color: rgba(255,255,255,0.2);
}
</style>
""", unsafe_allow_html=True)


# PROJECT INTRODUCTION
st.title("🛒 BigMart Sales Prediction")

st.subheader("Intelligent Sales Forecasting Using Machine Learning")

st.write(
    "This application uses an XGBoost Regression model to predict "
    "product sales based on product characteristics and outlet information. "
    "The project demonstrates how machine learning can support sales "
    "forecasting, inventory planning, and data-driven business decisions."
)

st.divider()


# INPUT SECTION
st.subheader("Enter Product and Outlet Information")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Product Information")

    item_weight = st.number_input(
        "Item Weight", min_value=0.0, value=1.0, step=0.1
    )

    item_visibility = st.number_input(
        "Item Visibility", min_value=0.0, value=0.05,
        step=0.01, format="%.4f"
    )

    item_mrp = st.number_input(
        "Item MRP", min_value=0.0, value=100.0, step=1.0
    )

with col2:
    st.markdown("### Outlet Information")

    outlet_id = st.selectbox(
        "Outlet Identifier", options=list(le_outlet_id.classes_)
    )

    outlet_type = st.selectbox(
        "Outlet Type", options=list(le_outlet_type.classes_)
    )

    outlet_age = st.number_input(
        "Outlet Age (Years)", min_value=0, value=10, step=1
    )


st.divider()


# PREDICTION
if st.button("Predict Sales", type="primary", use_container_width=True):

    try:
        outlet_id_encoded = le_outlet_id.transform([outlet_id])[0]
        outlet_type_encoded = le_outlet_type.transform([outlet_type])[0]

        input_data = pd.DataFrame(
            [[
                item_weight,
                item_visibility,
                item_mrp,
                outlet_id_encoded,
                outlet_type_encoded,
                outlet_age
            ]],
            columns=[
                "Item_Weight",
                "Item_Visibility",
                "Item_MRP",
                "Outlet_Identifier",
                "Outlet_Type",
                "Outlett_age"
            ]
        )

        prediction = model.predict(input_data)[0]

        st.success("Sales prediction generated successfully!")

        st.subheader("Prediction Result")
        st.metric("Predicted Sales", f"{prediction:,.2f}")

        st.info(
            "Prediction generated using your trained XGBoost Regression model."
        )

        # MODEL PERFORMANCE
        st.divider()
        st.subheader("Model Performance")

        st.caption("Previously reported evaluation results:")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("R² Score", "0.6280")

        with col2:
            st.metric("RMSE", "965.12")

        with col3:
            st.metric("MSE", "931,451.88")

        st.caption(
            "These reported metrics must be verified against the final "
            "model's test-set evaluation before publication."
        )

    except Exception as e:
        st.error(f"Prediction error: {e}")


# FOOTER
st.divider()

st.markdown(
    "<center><b>Developed by Ephrem Ftye</b><br>"
    "Data Science | Machine Learning | XGBoost Regression</center>",
    unsafe_allow_html=True
)