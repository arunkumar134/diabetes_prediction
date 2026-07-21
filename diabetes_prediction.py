import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("dtc.pkl")

def main():

    st.title("🩺 Diabetes Prediction System")
    st.write(
        "Enter the patient's medical details below to predict whether "
        "the patient is likely to have diabetes."
    )

    # ---------------- Numerical Inputs ---------------- #

    age = st.number_input(
        "Age",
        min_value=1,
        max_value=120,
        value=30
    )

    bmi = st.number_input(
        "BMI",
        min_value=10.0,
        max_value=60.0,
        value=25.0,
        step=0.1
    )

    glucose = st.number_input(
        "Glucose Level",
        min_value=50.0,
        max_value=500.0,
        value=100.0,
        step=1.0
    )

    blood_pressure = st.number_input(
        "Blood Pressure",
        min_value=50,
        max_value=250,
        value=120
    )

    cholesterol = st.number_input(
        "Cholesterol",
        min_value=50,
        max_value=500,
        value=180
    )

    insulin = st.number_input(
        "Insulin",
        min_value=0,
        max_value=1000,
        value=80
    )

    hba1c = st.number_input(
        "HbA1c",
        min_value=0.0,
        max_value=20.0,
        value=5.5,
        step=0.1
    )

    # ---------------- Categorical Inputs ---------------- #

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    smoking_status = st.selectbox(
        "Smoking Status",
        ["Never", "Former", "Current"]
    )

    physical_activity = st.selectbox(
        "Physical Activity",
        ["Low", "Moderate", "High"]
    )

    family_history = st.selectbox(
        "Family History of Diabetes",
        ["No", "Yes"]
    )

    # ---------------- Encoding ---------------- #

    gender_map = {
        "Male": 1,
        "Female": 0
    }

    smoking_map = {
        "Never": 0,
        "Former": 1,
        "Current": 2
    }

    activity_map = {
        "Low": 0,
        "Moderate": 1,
        "High": 2
    }

    family_history_map = {
        "No": 0,
        "Yes": 1
    }

    input_data = pd.DataFrame(
        [[
            age,
            gender_map[gender],
            bmi,
            glucose,
            blood_pressure,
            cholesterol,
            insulin,
            hba1c,
            smoking_map[smoking_status],
            activity_map[physical_activity],
            family_history_map[family_history]
        ]],
        columns=[
            "Age",
            "Gender",
            "BMI",
            "Glucose",
            "Blood_Pressure",
            "Cholesterol",
            "Insulin",
            "HbA1c",
            "Smoking_Status",
            "Physical_Activity",
            "Family_History"
        ]
    )

    # ---------------- Prediction ---------------- #

    if st.button("Predict Diabetes"):

        prediction = model.predict(input_data)[0]

        if prediction == 1 or prediction == "Yes":
            st.error("⚠️ The patient is likely to have diabetes.")
        else:
            st.success("✅ The patient is unlikely to have diabetes.")

        # Optional probability output
        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(input_data)

            diabetic_prob = probability[0][1] * 100

            st.write(
                f"Probability of Diabetes: "
                f"**{diabetic_prob:.2f}%**"
            )


if __name__ == "__main__":
    main()