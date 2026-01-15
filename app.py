import streamlit as st
import numpy as np
import joblib

st.set_page_config(page_title="Fraud Detection App", layout="centered")

st.title("Credit Card Fraud Detection")
st.write("Enter transaction details to check whether it is fraud or not.")

model = joblib.load("models/random_forest_fraud.pkl")

v_features = []

for i in range(1, 29):
    value = st.number_input(f"V{i}", value=0.0)
    v_features.append(value)

amount = st.number_input("Transaction Amount", value=0.0)

features = np.array(v_features + [amount]).reshape(1, -1)

if st.button("Predict"):
    prediction = model.predict(features)

    if prediction[0] == 1:
        st.error("Fraudulent Transaction Detected!")
    else:
        st.success("Transaction is Normal")
