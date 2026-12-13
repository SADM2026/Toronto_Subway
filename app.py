import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Configure app
st.set_page_config(page_title="Toronto Subway Delay Predictor", layout="centered")
st.title("🚇 Toronto Subway Delay Predictor")
st.write("Enter details below to predict subway delays using the trained Random Forest model.")

# Load the saved model pipeline
@st.cache_resource
def load_model():
    return joblib.load('rf_model.sav')

model = load_model()

# Input fields
col1, col2 = st.columns(2)

with col1:
    date_val = st.text_input("Date (DD-MM-YYYY)", value="01-01-2025")
    time_val = st.text_input("Time (HH:MM)", value="08:00")
    day_val = st.selectbox("Day", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
    station_val = st.text_input("Station", value="BLOOR STATION")
    code_val = st.text_input("Code", value="PUTR")

with col2:
    bound_val = st.selectbox("Bound", ["E", "W", "N", "S"])
    line_val = st.selectbox("Line", ["BD", "YU", "SHP", "SRT"])
    min_gap = st.number_input("Min Gap", min_value=0, value=5)
    vehicle = st.number_input("Vehicle", min_value=0, value=5000)

# Prepare input data
input_df = pd.DataFrame({
    'Date': [date_val],
    'Time': [time_val],
    'Day': [day_val],
    'Station': [station_val],
    'Code': [code_val],
    'Min Gap': [min_gap],
    'Bound': [bound_val],
    'Line': [line_val],
    'Vehicle': [vehicle]
})

if st.button("Predict Delay"):
    try:
        prediction = model.predict(input_df)[0]
        st.success(f"Predicted Delay: **{prediction:.2f} minutes**")
    except Exception as e:
        st.error(f"Error making prediction: {e}")
