import streamlit as st
import pandas as pd
import numpy as np
import joblib, json

st.set_page_config(page_title="Diabetes 30-day Readmission Predictor", layout="centered")
st.title("Diabetes 30-day Readmission Predictor")

# ======================
# Load saved artifacts
# ======================
model = joblib.load("rf_readmit.pkl")
scaler = joblib.load("scaler_readmit.pkl")
with open("feature_names_readmit.json", "r") as f:
    feature_names = json.load(f)

# ======================
# User inputs
# ======================
st.subheader("🧍 Patient Information")

time_in_hospital = st.number_input("Days in hospital", min_value=0, value=3, step=1)
num_prior_visits = st.number_input("Total previous visits", min_value=0, value=1, step=1)
num_medications = st.number_input("Number of medications", min_value=0, value=5, step=1)
num_lab_procedures = st.number_input("Number of lab procedures", min_value=0, value=40, step=1)
num_diagnoses = st.number_input("Number of diagnoses", min_value=0, value=5, step=1)

a1c_choice = st.selectbox("A1C test result", options=["None", "Norm", ">7", ">8"], index=0)
a1c_map = {"None": 0, "Norm": 1, ">7": 2, ">8": 3}
a1c_value = a1c_map[a1c_choice]

age_labels = [
    "[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)",
    "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)"
]
age_map = {label: i for i, label in enumerate(age_labels)}
age_choice = st.selectbox("Patient Age Range", options=age_labels, index=5)
age_group = age_map[age_choice]

gender_choice = st.selectbox("Gender", options=["Male", "Female"], index=1)
race_choice = st.selectbox(
    "Race",
    options=["Caucasian", "AfricanAmerican", "Asian", "Hispanic", "Other"],
    index=0
)

# ======================
# Build input DataFrame
# ======================
input_dict = {
    "time_in_hospital": time_in_hospital,
    "num_prior_visits": num_prior_visits,
    "num_medications": num_medications,
    "num_lab_procedures": num_lab_procedures,
    "num_diagnoses": num_diagnoses,
    "A1C_cat": a1c_value,
    "age_group": age_group,
    "gender": gender_choice,
    "race": race_choice,
}

input_df = pd.DataFrame([input_dict])

# One-hot encode categorical columns (like training)
input_df = pd.get_dummies(input_df, columns=["gender", "race"], drop_first=True)

# Align columns with training features
for col in feature_names:
    if col not in input_df.columns:
        input_df[col] = 0
input_df = input_df[feature_names]

# ======================
# Predict on button click
# ======================
if st.button("🔍 Predict Readmission Risk"):
    try:
        input_scaled = scaler.transform(input_df)
        pred = model.predict(input_scaled)[0]
        prob = model.predict_proba(input_scaled)[0][1] * 100  # convert to percent

        # Decision threshold (in %)
        threshold = 30  

        st.subheader("📊 Prediction Result:")
        if prob > threshold:
            st.error(f"⚠️ High risk of 30-day readmission — probability {prob:.2f}%")
        else:
            st.success(f"✅ Low risk of 30-day readmission — probability {prob:.2f}%")

        st.markdown("---")
        st.caption("Model trained on Diabetes 130-US Hospitals (1999–2008) dataset.")
    except Exception as e:
        st.error(f"Error during prediction: {e}")
