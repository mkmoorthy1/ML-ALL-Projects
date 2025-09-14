import streamlit as st
import pandas as pd
import joblib

model = joblib.load("logistic_model.pkl")
scaler = joblib.load("scaler.pkl")
train_columns = joblib.load("columns.pkl")

st.title("Heart Stroke Prediction by akarsh")
st.markdown("Provide the following details to check your heart stroke risk:")

# Collect user input
age = st.slider("Age", 28, 80, 42)
sex = st.selectbox("Sex", ["M", "F"])
chest_pain = st.selectbox("Chest Pain Type", ["ATA", "NAP", "TA", "ASY"])
resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)
cholesterol = st.number_input("Cholesterol (mg/dL)", 100, 600, 200)
fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dL", [0, 1])
resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
max_hr = st.slider("Max Heart Rate", 60, 202, 150)
exercise_angina = st.selectbox("Exercise-Induced Angina", ["Y", "N"])
oldpeak = st.slider("Oldpeak (ST Depression)", 0.0, 6.0, 1.0)
st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

cat_columns = ['Sex', 'ChestPainType', 'RestingECG', 'ExerciseAngina', 'ST_Slope']
num_columns = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak']

input_data = pd.DataFrame([{
    "Age": age,
    "RestingBP": resting_bp,
    "Cholesterol": cholesterol,
    "MaxHR": max_hr,
    "Oldpeak": oldpeak,
    "Sex": sex,
    "ChestPainType": chest_pain,
    "RestingECG": resting_ecg,
    "ExerciseAngina": exercise_angina,
    "ST_Slope": st_slope
}])

input_data[num_columns] = scaler.transform(input_data[num_columns])
input_data = pd.get_dummies(input_data, drop_first=True)

# handles missing columns after one-hot encoding and fills them with 0

input_data = input_data.reindex(columns=train_columns, fill_value=0)

prediction = model.predict(input_data)[0]

if st.button("Predict"):
    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.error("⚠️ High Risk of Heart Disease")
    else:
        st.success("✅ Low Risk of Heart Disease")
