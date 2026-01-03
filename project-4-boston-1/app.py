import streamlit as st
import joblib
import numpy as np


model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')

st.title("House Price Prediction")



CRIM = st.number_input("CRIM", value=0.05644)
ZN = st.number_input("ZN", value=40.0)
INDUS = st.number_input("INDUS", value=6.41)
CHAS = st.number_input("CHAS", value=1.0)
NOX = st.number_input("NOX", value=0.447)
RM = st.number_input("RM", value=6.758)
AGE = st.number_input("AGE", value=32.9)
DIS = st.number_input("DIS", value=4.0776)
RAD = st.number_input("RAD",value=4.0)
TAX = st.number_input("TAX", value=254.0)
PTRATIO = st.number_input("PTRATIO",value=17.6)
B = st.number_input("B", value=396.90)
LSTAT = st.number_input("LSTAT", value=3.53)

data = [CRIM, ZN, INDUS, CHAS, NOX, RM, AGE, DIS, RAD, TAX, PTRATIO,B,LSTAT]


input = scaler.transform(np.array(data).reshape(1, -1))
prediction = model.predict(input)[0]

if st.button("Predicit House Price"):
    st.success(f"House Price prediction is ${prediction: .2f}")
