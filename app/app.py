import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="California House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

# --------------------------------------------------
# Load Trained Model
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "model",
    "best_regression_model.pkl"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

# --------------------------------------------------
# Application Title
# --------------------------------------------------

st.title("🏠 California House Price Prediction")

st.write(
    "Predict California house prices using a trained "
    "Machine Learning Regression Model."
)

st.divider()

# --------------------------------------------------
# Input Features
# --------------------------------------------------

st.subheader("Enter House Details")

col1, col2 = st.columns(2)

with col1:
    med_inc = st.number_input(
        "Median Income",
        min_value=0.0,
        max_value=15.0,
        value=5.0,
        step=0.1
    )

    house_age = st.number_input(
        "House Age",
        min_value=1.0,
        max_value=52.0,
        value=30.0,
        step=1.0
    )

    ave_rooms = st.number_input(
        "Average Rooms",
        min_value=1.0,
        max_value=20.0,
        value=5.5,
        step=0.1
    )

    ave_bedrms = st.number_input(
        "Average Bedrooms",
        min_value=0.2,
        max_value=5.0,
        value=1.1,
        step=0.1
    )

with col2:
    population = st.number_input(
        "Population",
        min_value=1.0,
        max_value=35000.0,
        value=1000.0,
        step=100.0
    )

    ave_occup = st.number_input(
        "Average Occupancy",
        min_value=1.0,
        max_value=20.0,
        value=3.0,
        step=0.1
    )

    latitude = st.number_input(
        "Latitude",
        min_value=32.5,
        max_value=42.0,
        value=34.05,
        step=0.01
    )

    longitude = st.number_input(
        "Longitude",
        min_value=-124.5,
        max_value=-114.0,
        value=-118.25,
        step=0.01
    )

st.divider()

# --------------------------------------------------
# Prediction
# --------------------------------------------------

if st.button("Predict House Price", type="primary", use_container_width=True):

    input_data = pd.DataFrame([{
        "MedInc": med_inc,
        "HouseAge": house_age,
        "AveRooms": ave_rooms,
        "AveBedrms": ave_bedrms,
        "Population": population,
        "AveOccup": ave_occup,
        "Latitude": latitude,
        "Longitude": longitude
    }])

    try:
        prediction = model.predict(input_data)[0]

        # California Housing target is in units of $100,000
        predicted_price = prediction * 100000

        st.success("Prediction Completed!")

        st.subheader("Predicted House Price")

        st.metric(
            label="Estimated Property Value",
            value=f"${predicted_price:,.2f}"
        )

        st.info(
            f"Model Prediction: {prediction:.4f} "
            "(units of $100,000)"
        )

        st.caption(
            "This is a machine learning estimate, not a "
            "professional property valuation."
        )

    except Exception as e:
        st.error(f"Prediction failed: {e}")

# --------------------------------------------------
# Footer
# --------------------------------------------------

st.divider()

st.caption(
    "Developed using Python, Streamlit and Scikit-learn | "
    "California Housing Price Prediction"
)