import streamlit as st
import pickle
import numpy as np
import pandas as pd

# import the model
pipe = pickle.load(open('model.pkl', 'rb'))
df = pickle.load(open('df.pkl', 'rb'))



st.title("Laptop Price Prediction")

company = st.selectbox("Company", [
    'Apple', 'HP', 'Acer', 'Asus', 'Dell', 'Lenovo', 'Chuwi', 'MSI',
    'Microsoft', 'Toshiba', 'Huawei', 'Xiaomi', 'Vero', 'Razer', 'Mediacom',
    'Samsung', 'Google', 'Fujitsu', 'LG'
])

TypeName = st.selectbox("Please Select Type Of the Laptop", [
    'Ultrabook', 'Notebook', 'Netbook', 'Gaming', '2 in 1 Convertible',
    'Workstation'
])

weight= st.slider("Weight Of the Laptop",min_value=0.7,max_value=4.5,value=1.5)

screen_size = st.slider('Scrensize in inches', 10.0, 18.0, 13.0)

Ram = st.selectbox("Ram", [8, 16, 4, 2, 12, 6, 32, 24, 64])

touchScreen= st.selectbox("Touch Screen", ['No', 'Yes'])

ips = st.selectbox("IPS", ['No', 'Yes'])

Resolution = st.selectbox("Resolution", [
    '2560x1600', '1440x900', '1920x1080', '2880x1800', '1366x768', '2304x1440',
    '3200x1800', '1920x1200', '2256x1504', '3840x2160', '2160x1440',
    '2560x1440', '1600x900', '2736x1824', '2400x1600'
])

CPU = st.selectbox("Select CPU Brand", [
    'Intel Core i5', 'Intel Core i7', 'AMD Processor', 'Intel Core i3',
    'Other Intel Processor'
])

hdd = st.selectbox('HDD(in GB)', [0, 128, 256, 512, 1024, 2048])

ssd = st.selectbox('SSD(in GB)', [0, 8, 128, 256, 512, 1024])


Gpu = st.selectbox("GPU", ["Intel", "Nvidia", "AMD", "ARM"])

os = st.selectbox("Operating System", ['Windows','Mac', 'Others/No OS/Linux'])



if st.button('Predict Price'):
    # query
    ppi = None
    if touchScreen == 'Yes':
        touchScreen = 1
    else:
        touchScreen = 0

    if ips == 'Yes':
        ips = 1
    else:
        ips = 0

    X_res = int(Resolution.split('x')[0])
    Y_res = int(Resolution.split('x')[1])
    ppi = ((X_res**2) + (Y_res**2))**0.5 / screen_size
    # query = np.array([
    #     company, type, ram, weight, touchscreen, ips, ppi, cpu, hdd, ssd, gpu,
    #     os
    # ])

    query = {
        'Company': company,
        'TypeName': TypeName,
        'Ram': Ram,
        'Weight': weight,
        'Touchscreen': touchScreen,
        'Ips': ips,
        'ppi': ppi,
        'Cpu brand': CPU,
        'Hdd': hdd,
        'Ssd': ssd,
        'Gpu Brand': Gpu,
        'os': os,
        'ppi': ppi,
        'HDD': hdd,
        'SSD': ssd
    }

    query_df = pd.DataFrame([query])

    predicted_price = np.exp(pipe.predict(query_df)[0])
    st.header(int(predicted_price))
