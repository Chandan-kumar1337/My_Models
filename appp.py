import streamlit as st
import pandas as pd
import joblib

model = joblib.load("DT_M2.pkl")
scaler = joblib.load("scaler.pkl")
expected_columns = joblib.load("M2_columns.pkl")

st.markdown(
    "<h1 style='font-size: 20px;'>Are you Depressed? - By Chandan😎(1337)</h1>",
    unsafe_allow_html=True
)

st.markdown("\n\nProvide the following details to check whether you are depressed or not:")

# Collect user input

gender = st.selectbox("Gender", ["Male", "Female"])

age = st.slider("Age", 17, 28, 23)

family_background = st.selectbox(
    "Family Background",
    ["Lower Middle class", "Middle class", "Rich class"]
)

relationship_status = st.selectbox(
    "Relationship Status",
    ["Single", "In a Relationship", "Complicated"]
)

marital_status = st.selectbox(
    "Marital Status",
    ["Unmarried", "Married", "Separated"]
)

living_style = st.selectbox(
    "Living Style",
    ["Bachelor", "Family"]
)

current_semester = st.slider(
    "Current Semester", 0, 13, 5
)

cgpa = st.slider(
    "CGPA", 5, 10, 8, step=0.10
)

friend_circle = st.selectbox(
    "Friend Circle", ["Yes", "No"]
)

health_condition = st.selectbox(
    "Health Condition",
    ["Good", "Normal", "Abnormal", "Critical"]
)

cost_without_study = st.number_input(
    "Cost Without Study",
    0, 32000, 9500
)

home_division = st.selectbox(
    "Home Division",
    [
        "Barisal", "Chittagong", "Dhaka", "Khulna",
        "Mymensingh", "Rajshahi", "Rangpur", "Sylhet"
    ]
)


# When Predict is clicked

if st.button("Predict"):
    raw_input = {
        'Age': age,
        'Current_semester': current_semester,
        'CGPA': cgpa,
        'Cost_without_study': cost_without_study,
        'Gender_' + gender: 1,
        'Family_background_' + family_background: 1,
        'Relationship_status_' + relationship_status: 1,
        'Marital_status_' + marital_status: 1,
        'Living_style_' + living_style: 1,
        'friend_circle_' + friend_circle: 1,
        'Health_condition_' + health_condition: 1,
        'Home_division_' + home_division: 1
    }

    input_df = pd.DataFrame([raw_input])

    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[expected_columns]
    scaled_input = scaler.transform(input_df)
    prediction = model.predict(scaled_input)[0]

    if prediction == 1:
        st.error("High Risk of Depression\n(Kis bat ki takleef hai aapko 😟)")
    else:
        st.success("Low Risk of Depression\n(Are aap to chill bande ho yar 😎)")


