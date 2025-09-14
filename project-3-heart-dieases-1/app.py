import streamlit as st
import pickle
import numpy as np

import matplotlib.pyplot as plt

model = pickle.load(open("heart1.pkl", "rb"))
encoders = pickle.load(open("label_encoders.pkl", "rb"))
st.title("Heart Disease Prediction")

Age = st.slider("Age", 28, 80, 42)
Sex = st.selectbox("Sex", ['M', 'F'])
Chestpain = st.selectbox("Chest Pain Type", [
    'ASY',
    'ATA',
    'NAP',
    'TA',
])
Restingbp = st.slider("Resting Blood Pressure", 80, 200, 120)

Cholesterol = st.slider("Cholesterol", 85, 600, 200)

FastingBS = st.selectbox("Fasting Blood Sugar", [False, True])
RestingECG = st.selectbox("Resting ECG", ['Normal', 'ST', 'LVH'])

MaxHR = st.slider("Max Heart Rate", 60, 202, 120)
ExerciseAngina = st.selectbox("Exercise Induced Angina", ['Y', 'N'])

Oldpeak = st.slider("Oldpeak", 0.0, 6.2, 1.0)
stSlope = st.selectbox("ST Slope", ['Up', 'Flat', 'Down'])

if st.button("Predict Risk"):
    input_data = [
        Age,
        encoders['Sex'].transform([Sex])[0],
        encoders['ChestPainType'].transform([Chestpain])[0],
        Restingbp,
        Cholesterol,
        FastingBS,
        encoders['RestingECG'].transform([RestingECG])[0],
        MaxHR,
        encoders['ExerciseAngina'].transform([ExerciseAngina])[0],
        Oldpeak,
        encoders['ST_Slope'].transform([stSlope])[0],
    ]

    prediction = model.predict([input_data])[0]
    if prediction == 1:
        st.error("High Risk of Heart Disease")
    else:
        st.success("Low Risk of Heart Disease")
