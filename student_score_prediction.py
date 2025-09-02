import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Page config
st.set_page_config(page_title="Student Exam Score Predictor", layout="centered")

st.title("🎓 Student Exam Score Predictor")
st.write(
    """
    This app predicts the final exam percentage of a student (0–10) using a **regression model** based on:
    - Number of hours studied
    - Previous exam score
    - Number of absences (penalty)
    """
)

# Load dataset
@st.cache_data
def load_data():
    df = pd.read_csv("student-por.csv")
    return df

df = load_data()

if st.checkbox("Show Raw Dataset"):
    st.write(df.head())

# Select predictors (only studytime and G1)
X = df[["studytime", "G1"]]

# Target: normalize to 0–10
y = (df["G3"] / 2).clip(0, 10)

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train regression model
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)
model = LinearRegression()
model.fit(X_train, y_train)

# Input form
st.subheader("Enter Student Data")

with st.form(key="input_form"):
    study_time = st.number_input(
        "Study Time (1= <2hrs, 2=2-5hrs, 3=5-10hrs, 4=10+hrs)", min_value=1, max_value=4, value=2
    )
    prev_exam_score = st.number_input(
        "Previous Exam Score (G1)", min_value=0, max_value=20, value=10
    )
    absences = st.number_input(
        "Number of Absences", min_value=0, max_value=30, value=3
    )
    submit = st.form_submit_button(label="Predict Exam Percentage")

if submit:
    # Prepare input for regression
    input_df = pd.DataFrame({
        "studytime": [study_time],
        "G1": [prev_exam_score]
    })

    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)[0]

    # Subtract penalty for absences
    penalty_per_absence = 0.15
    prediction -= absences * penalty_per_absence

    # Clip prediction to 0–10
    prediction = np.clip(prediction, 0, 10)
    prediction = round(prediction, 2)

    st.subheader("Predicted Exam Percentage")
    st.write(f"🎯 **{prediction} / 10**")

    # Suggestions
    st.subheader("Suggestions for Improvement")

    if prediction >= 8:
        st.success("🌟 Excellent predicted performance! Keep maintaining your effort.")
    elif prediction >= 6:
        st.info("👍 Good predicted performance. A bit more consistency could help.")
    elif prediction >= 4:
        st.warning("⚠️ Predicted performance is average. Consider studying more and attending regularly.")
    else:
        st.error("❗ Low predicted performance. Immediate action is recommended.")

    if study_time < 3:
        st.write("✅ Increase study time to improve your understanding.")
    else:
        st.write("👍 Study time is sufficient.")

    if prev_exam_score < 10:
        st.write("✅ Focus on revising previous topics to improve base knowledge.")
    else:
        st.write("👍 Previous performance looks good.")

    if absences > 5:
        st.write("⚠️ Reduce absences to improve consistency.")
    else:
        st.write("👍 Attendance is good.")
