import streamlit as st
import pandas as pd
import joblib
import numpy as np
import sys
import sklearn

# Configure app
st.set_page_config(page_title="Toronto Subway Delay Classifier", layout="centered")
st.title("ၰ Toronto Subway Delay Predictor")

# Diagnostic Info sidebar
st.sidebar.header("⚙️ Deployment Diagnostics")
st.sidebar.write(f"**Python Version:** {sys.version.split()[0]}")
st.sidebar.write(f"**scikit-learn Version:** {sklearn.__version__}")

st.write("Enter subway trip details to predict whether a delay will occur.")

# Load the saved model pipeline
@st.cache_resource
def load_model():
    return joblib.load('model.sav')

try:
    model = load_model()
    st.sidebar.success("✅ Model loaded successfully!")
except Exception as e:
    st.error(f"❌ Error loading model.sav: {e}")
    st.info("If this is a version mismatch, please ensure you rebooted/synced the app after requirements.txt was updated.")
    st.stop()

# Input fields
col1, col2 = st.columns(2)

with col1:
    date_val = st.text_input("Date (DD-MM-YYYY)", value="01-04-2026")
    time_val = st.text_input("Time (HH:MM)", value="06:17")
    day_val = st.selectbox("Day", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
    station_val = st.text_input("Station", value="SHERBOURNE STATION")
    code_val = st.text_input("Code", value="MUIS")

with col2:
    bound_val = st.selectbox("Bound", ["E", "W", "N", "S"])
    line_val = st.selectbox("Line", ["BD", "YU", "SHP", "SRT"])
    min_gap = st.number_input("Min Gap", min_value=0, value=0)

# Prepare input data matching model schema
input_df = pd.DataFrame({
    'Date': [date_val],
    'Time': [time_val],
    'Day': [day_val],
    'Station': [station_val],
    'Code': [code_val],
    'Min Gap': [min_gap],
    'Bound': [bound_val],
    'Line': [line_val]
})

if st.button("Predict Delay"):
    try:
        prediction = model.predict(input_df)[0]
        probabilities = model.predict_proba(input_df)[0]

        if prediction == 1:
            st.error(f"ၰ Prediction: **Delay is highly likely!** (Probability: {probabilities[1]:.2%})")
        else:
            st.success(f"✅ Prediction: **No Delay expected.** (Probability of no delay: {probabilities[0]:.2%})")
    except Exception as e:
        st.error(f"Error making prediction: {e}")
