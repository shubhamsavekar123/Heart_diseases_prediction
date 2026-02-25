import streamlit as st
import pandas as pd
import pickle

# ----------------------------
# Load Model + Scaler + Columns
# ----------------------------
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("columns.pkl", "rb") as f:
    expected_columns = pickle.load(f)

st.set_page_config(page_title="Heart Disease Predictor", page_icon="❤️")

st.title("❤️ Heart Disease Prediction App")

# ----------------------------
# Input Section
# ----------------------------
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", 18, 100, 40)
    sex = st.selectbox("Sex (0=Female,1=Male)", [0, 1])
    cp = st.selectbox("Chest Pain Type (0-3)", [0,1,2,3])
    trestbps = st.number_input("Resting BP", 80, 200, 120)
    chol = st.number_input("Cholesterol", 100, 400, 200)
    fbs = st.selectbox("Fasting Blood Sugar > 120", [0,1])

with col2:
    restecg = st.selectbox("Rest ECG (0-2)", [0,1,2])
    thalach = st.number_input("Max Heart Rate", 60, 220, 150)
    exang = st.selectbox("Exercise Induced Angina", [0,1])
    oldpeak = st.number_input("Oldpeak", 0.0, 6.0, 1.0)
    slope = st.selectbox("Slope (0-2)", [0,1,2])
    ca = st.selectbox("Major Vessels (0-3)", [0,1,2,3])
    thal = st.selectbox("Thal (0-3)", [0,1,2,3])

# ----------------------------
# Prediction
# ----------------------------
if st.button("Predict"):

    input_data = pd.DataFrame({
        'age':[age],
        'sex':[sex],
        'trestbps':[trestbps],
        'chol':[chol],
        'fbs':[fbs],
        'thalach':[thalach],
        'exang':[exang],
        'oldpeak':[oldpeak],
        'slope':[slope],
        'ca':[ca],
        'cp':[cp],
        'restecg':[restecg],
        'thal':[thal]
    })

    # Dummy encoding
    input_data = pd.get_dummies(input_data,
                                columns=['cp','restecg','thal'],
                                drop_first=True)

    # Add missing columns
    for col in expected_columns:
        if col not in input_data.columns:
            input_data[col] = 0

    # Ensure correct order
    input_data = input_data[expected_columns]

    # Proper scaling
    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)
    probability = model.predict_proba(input_scaled)

    st.subheader("Prediction Result")

    if prediction[0] == 1:
        st.error("⚠ High Risk of Heart Disease")
    else:
        st.success("✅ Low Risk of Heart Disease")

    st.write(f"Confidence: {probability[0][prediction[0]]*100:.2f}%")
