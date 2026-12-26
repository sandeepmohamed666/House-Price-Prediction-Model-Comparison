

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# --------------------------------------------------
# 1. Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="California House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

# --------------------------------------------------
# 2. Project Paths
# --------------------------------------------------

# app.py is inside the app directory.
# Go one level up to reach the project root.

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "model"

MODEL_PATH = MODEL_DIR / "best_regression_model.pkl"
SCALER_PATH = MODEL_DIR / "scaler.pkl"

# --------------------------------------------------
# 3. Load Trained Model and Scaler
# --------------------------------------------------

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    scaler = None

    # Load scaler if available
    if SCALER_PATH.exists():
        scaler = joblib.load(SCALER_PATH)

    return model, scaler


try:
    model, scaler = load_model()

except Exception as e:
    st.error(f"Unable to load model: {e}")

    st.info(
        "Please verify that best_regression_model.pkl "
        "exists inside the project-level model folder."
    )

    st.stop()

# --------------------------------------------------
# 4. Application Title
# --------------------------------------------------

st.title("🏠 California House Price Prediction")

st.write(
    """
    Predict California house prices using a trained
    Machine Learning Regression Model.

    Enter the housing details below to generate
    an estimated house price.
    """
)

st.divider()

# --------------------------------------------------
# 5. Input Features
# --------------------------------------------------

st.subheader("🏡 Enter House Details")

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
# 6. Prediction
# --------------------------------------------------

if st.button(
    "🔮 Predict House Price",
    type="primary",
    use_container_width=True
):

    # Prepare input data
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

        # Apply scaling only if a separate fitted scaler
        # was saved during model training.
        model_input = input_data.copy()

        if scaler is not None:
            model_input = pd.DataFrame(
                scaler.transform(input_data),
                columns=input_data.columns
            )

        # Generate prediction
        prediction = model.predict(model_input)[0]

        # California Housing target is in units of $100,000
        predicted_price = prediction * 100000

        # Display results
        st.success("✅ Prediction Completed Successfully!")

        st.subheader("🏠 Predicted House Price")

        st.metric(
            label="Estimated Property Value",
            value=f"${predicted_price:,.2f}"
        )

        st.info(
            f"Model Prediction: {prediction:.4f} "
            "(units of $100,000)"
        )

        # Prediction summary
        st.subheader("📊 Input Summary")

        st.dataframe(
            input_data,
            use_container_width=True,
            hide_index=True
        )

        # Download prediction result
        output_data = input_data.copy()

        output_data["Predicted_House_Value"] = prediction
        output_data["Predicted_Price_USD"] = predicted_price

        csv = output_data.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="📥 Download Prediction CSV",
            data=csv,
            file_name="house_price_prediction.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.caption(
            "This prediction is a machine learning estimate "
            "and not a professional property valuation."
        )

    except Exception as e:

        st.error(f"Prediction failed: {e}")

# --------------------------------------------------
# 7. Model Information
# --------------------------------------------------

with st.expander("ℹ️ Model Information"):

    st.write(f"**Model:** {type(model).__name__}")

    st.write(
        f"**Scaler:** "
        f"{type(scaler).__name__ if scaler is not None else 'None / Included in model'}"
    )

    st.write(f"**Model Location:** `{MODEL_PATH}`")

# --------------------------------------------------
# 8. Footer
# --------------------------------------------------

st.divider()

st.caption(
    "Developed using Python, Pandas, Streamlit "
    "and Scikit-learn | California Housing Price Prediction"
)



# ========================================================================

# import streamlit as st
# import pandas as pd
# import numpy as np
# import joblib
# import os

# # --------------------------------------------------
# # Page Configuration
# # --------------------------------------------------

# st.set_page_config(
#     page_title="California House Price Prediction",
#     page_icon="🏠",
#     layout="centered"
# )

# # --------------------------------------------------
# # Load Trained Model
# # --------------------------------------------------

# BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# MODEL_PATH = os.path.join(
#     BASE_DIR,
#     "model",
#     "best_regression_model.pkl"
# )

# @st.cache_resource
# def load_model():
#     return joblib.load(MODEL_PATH)

# try:
#     model = load_model()
# except Exception as e:
#     st.error(f"Unable to load model: {e}")
#     st.stop()

# # --------------------------------------------------
# # Application Title
# # --------------------------------------------------

# st.title("🏠 California House Price Prediction")

# st.write(
#     "Predict California house prices using a trained "
#     "Machine Learning Regression Model."
# )

# st.divider()

# # --------------------------------------------------
# # Input Features
# # --------------------------------------------------

# st.subheader("Enter House Details")

# col1, col2 = st.columns(2)

# with col1:
#     med_inc = st.number_input(
#         "Median Income",
#         min_value=0.0,
#         max_value=15.0,
#         value=5.0,
#         step=0.1
#     )

#     house_age = st.number_input(
#         "House Age",
#         min_value=1.0,
#         max_value=52.0,
#         value=30.0,
#         step=1.0
#     )

#     ave_rooms = st.number_input(
#         "Average Rooms",
#         min_value=1.0,
#         max_value=20.0,
#         value=5.5,
#         step=0.1
#     )

#     ave_bedrms = st.number_input(
#         "Average Bedrooms",
#         min_value=0.2,
#         max_value=5.0,
#         value=1.1,
#         step=0.1
#     )

# with col2:
#     population = st.number_input(
#         "Population",
#         min_value=1.0,
#         max_value=35000.0,
#         value=1000.0,
#         step=100.0
#     )

#     ave_occup = st.number_input(
#         "Average Occupancy",
#         min_value=1.0,
#         max_value=20.0,
#         value=3.0,
#         step=0.1
#     )

#     latitude = st.number_input(
#         "Latitude",
#         min_value=32.5,
#         max_value=42.0,
#         value=34.05,
#         step=0.01
#     )

#     longitude = st.number_input(
#         "Longitude",
#         min_value=-124.5,
#         max_value=-114.0,
#         value=-118.25,
#         step=0.01
#     )

# st.divider()

# # --------------------------------------------------
# # Prediction
# # --------------------------------------------------

# if st.button("Predict House Price", type="primary", use_container_width=True):

#     input_data = pd.DataFrame([{
#         "MedInc": med_inc,
#         "HouseAge": house_age,
#         "AveRooms": ave_rooms,
#         "AveBedrms": ave_bedrms,
#         "Population": population,
#         "AveOccup": ave_occup,
#         "Latitude": latitude,
#         "Longitude": longitude
#     }])

#     try:
#         prediction = model.predict(input_data)[0]

#         # California Housing target is in units of $100,000
#         predicted_price = prediction * 100000

#         st.success("Prediction Completed!")

#         st.subheader("Predicted House Price")

#         st.metric(
#             label="Estimated Property Value",
#             value=f"${predicted_price:,.2f}"
#         )

#         st.info(
#             f"Model Prediction: {prediction:.4f} "
#             "(units of $100,000)"
#         )

#         st.caption(
#             "This is a machine learning estimate, not a "
#             "professional property valuation."
#         )

#     except Exception as e:
#         st.error(f"Prediction failed: {e}")

# # --------------------------------------------------
# # Footer
# # --------------------------------------------------

# st.divider()

# st.caption(
#     "Developed using Python, Streamlit and Scikit-learn | "
#     "California Housing Price Prediction"
# )

# # ============================================================================================================

# # streamlit run "D:\Maincrafts Technology\Artificial Intelligence & Machine Learning - Task 2\app\app.py"

# # ============================================================================================================
