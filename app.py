import streamlit as st
import pandas as pd
import numpy as np
import pickle
import base64
import plotly.express as px

def get_binary_file_downloader_html(df):
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="predictions.csv">Download Predictions CSV</a>'
    return href

st.title("Cardio Vascular Disease Prediction")

tab1, tab2, tab3 = st.tabs(['Predict', 'Bulk Predict', 'Model Information'])

with tab1:
    age = st.number_input("Age (years)", min_value=0, max_value=150)
    sex = st.selectbox("Sex", ["Male", "Female"])
    chest_pain = st.selectbox("Chest Pain Type", ["Typical Angina", "Atypical Angina", "Non-Anginal Pain", "Asymptomatic"])
    resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", min_value=0, max_value=300)
    chol = st.number_input("Serum Cholesterol (mg/dl)", min_value=0)
    fasting_bs = st.selectbox("Fasting Blood Sugar", ["<=120 mg/dl", ">=120 mg/dl"])
    resting_ecg = st.selectbox("Resting ECG results", ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"])
    max_hr = st.number_input("Maximum Heart Rate Achieved", min_value=60, max_value=202)
    exercise_angina = st.selectbox("Exercise-Induced Angina", ["Yes", "No"])
    oldpeak = st.number_input("Oldpeak (ST Depression)", min_value=0.0, max_value=10.0)
    st_slope = st.selectbox("Slope of Peak Exercise ST Segment", ["Upsloping", "Flat", "Downsloping"])

    sex = 0 if sex == "Male" else 1
    chest_pain = ["Typical Angina", "Atypical Angina", "Non-Anginal Pain", "Asymptomatic"].index(chest_pain)
    fasting_bs = 0 if fasting_bs == "<=120 mg/dl" else 1
    resting_ecg = ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"].index(resting_ecg)
    exercise_angina = 1 if exercise_angina == "Yes" else 0
    st_slope = ["Upsloping", "Flat", "Downsloping"].index(st_slope)

    input_data = pd.DataFrame({
        'Age': [age],
        'Sex': [sex],
        'ChestPainType': [chest_pain],
        'RestingBP': [resting_bp],
        'Cholesterol': [chol],
        'FastingBS': [fasting_bs],
        'RestingECG': [resting_ecg],
        'MaxHR': [max_hr],
        'ExerciseAngina': [exercise_angina],
        'Oldpeak': [oldpeak],
        'ST_Slope': [st_slope]
    })

    algonames = [ 'Logistic Regression', 'Random Forest', 'Support Vector Machine']
    modelnames = [ 'LogisticR.pkl', 'RandomForest.pkl', 'SVM.pkl']

    def predict_heart_disease(data):
        predictions = []
        for modelname in modelnames:
            with open(modelname, 'rb') as file:
                model = pickle.load(file)
                prediction = model.predict(data)
                predictions.append(prediction)
        return predictions

    if st.button("Submit"):
        st.subheader('Prediction Results')
        st.markdown('--------------------------')
        result = predict_heart_disease(input_data)
        for i in range(len(result)):
            st.subheader(algonames[i])
            if result[i][0] == 0:
                st.write("No Cardio Vascular disease detected.")
            else:
                st.write("Cardio Vascular Disease  detected.")

with tab2:
    st.title("Upload CSV File for Bulk Prediction")
    st.subheader("Instructions: Ensure columns match the training format exactly." \
    " The Training dataset Consist of  Age, Sex, Chest Pain, Resting Blood Pressure,Cholesterol, Fasting BP, ECG Result, Max Heart Rate, Exerciuse Induced Angina, St Depression, Slope Of Peak Exercise St segment.")
    

    uploaded_file = st.file_uploader("Upload a CSV File", type=["csv"])

    if uploaded_file is not None:
        input_data = pd.read_csv(uploaded_file)
        input_data.rename(columns={
            'RestingBp': 'RestingBP',
            'StSlope': 'ST_Slope'
        }, inplace=True)

        expected_columns = ['Age', 'Sex', 'ChestPainType', 'RestingBP', 'Cholesterol',
                            'FastingBS', 'RestingECG', 'MaxHR', 'ExerciseAngina', 'Oldpeak', 'ST_Slope']

        if set(expected_columns).issubset(input_data.columns):
            with open('LogisticR.pkl', 'rb') as file:
                model = pickle.load(file)

            input_data['Prediction LR'] = model.predict(input_data[expected_columns])
            st.subheader("Predictions:")
            st.write(input_data)
            st.markdown(get_binary_file_downloader_html(input_data), unsafe_allow_html=True)
        else:
            st.warning("Uploaded file is missing required columns.")
    else:
        st.info("Upload a CSV file to get predictions.")

with tab3:
    st.title("Model Comparison")
    data = {
        'Decision Trees': 80.97,
        'Logistic Regression': 85.86,
        'Random Forest': 84.23,
        'Support Vector Machine': 84.22
    }
    df = pd.DataFrame(list(data.items()), columns=['Model', 'Accuracy (%)'])
    fig = px.bar(df, x='Model', y='Accuracy (%)', title='Model Accuracy Comparison')
    st.plotly_chart(fig)
