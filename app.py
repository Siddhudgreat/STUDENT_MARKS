import streamlit as st
import numpy as np
import pickle

# Load trained model
model = pickle.load(open("student_model.pkl", "rb"))

st.title("📘 Student Performance Prediction")
st.write("Predict student exam marks before exams using Linear Regression.")

# Inputs
study_hours = st.slider("Daily Study Hours", 0, 10, 3)
attendance = st.slider("Attendance (%)", 40, 100, 75)
internal_marks = st.number_input("Internal Marks (out of 30)", 0, 30, 20)
assignments = st.slider("Assignments Score (0–10)", 0, 10, 7)
gpa_previous = st.slider("Previous Semester GPA (4–10)", 4.0, 10.0, 8.0)
extra_classes = st.number_input("Extra Classes Attended", 0, 20, 5)

# Prediction
if st.button("Predict Marks"):
    input_data = np.array([[study_hours, attendance, internal_marks,
                            assignments, gpa_previous, extra_classes]])
    
    predicted_marks = model.predict(input_data)[0]
    predicted_marks = max(0, min(100, predicted_marks))  # clip 0–100

    st.subheader("📌 Predicted Exam Marks:")
    st.success(f"{predicted_marks:.2f} / 100")
