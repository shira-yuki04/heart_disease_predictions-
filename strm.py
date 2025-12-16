import streamlit as st
import pandas as pd
import joblib
st.set_page_config(page_title=" Heart disease Predictor")
file_name = "strm.css"
def load_css(file_name):
    with open(file_name) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
load_css("strm.css")

model = joblib.load("best_model.pkl")
preprocessor = joblib.load("preprocessor.pkl")

st.markdown("<h1 style = 'color: #e63946;'>Heart Disease Prediction Dashboard</h1>", unsafe_allow_html=True)

st.write("Enter patient details below:")


with st.form("heart_form"):

    age = st.number_input("Age", 20, 120, 50)
    sex = st.selectbox("Sex", [0, 1])  # 0 = Female, 1 = Male
    chest_pain = st.selectbox("Chest Pain Type", [0, 1, 2, 3])
    resting_bp = st.number_input("Resting BP (systolic)", 80, 200, 130)
    cholesterol = st.number_input("Cholesterol", 100, 600, 250)
    fasting_bs = st.selectbox("Fasting Blood Sugar", [0, 1])
    rest_ecg = st.selectbox("Resting ECG", [0, 1, 2])
    max_hr = st.number_input("Max Heart Rate", 60, 220, 160)
    exercise_angina = st.selectbox("Exercise Angina", [0, 1])
    oldpeak = st.number_input("Oldpeak", 0.0, 10.0, 1.5)
    st_slope = st.selectbox("ST Slope", [0, 1, 2])
    submitted = st.form_submit_button("Predict Price")

input_data = pd.DataFrame([{
    "age": age,
    "sex": sex,
    "chest pain type": chest_pain,
    "resting bp s": resting_bp,
    "cholesterol": cholesterol,
    "fasting blood sugar": fasting_bs,
    "resting ecg": rest_ecg,
    "max heart rate": max_hr,
    "exercise angina": exercise_angina,
    "oldpeak": oldpeak,
    "ST slope": st_slope
}])


if submitted:
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")
    st.write("### **At Risk **" if prediction == 1 else "### **Not at Risk **")
    
    st.write(f"### Probability: {probability:.2f}")
