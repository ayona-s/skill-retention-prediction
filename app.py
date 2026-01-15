import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="Skill Retention Prediction",
    page_icon="📊",
    layout="centered"
)

# -------------------- TITLE --------------------
st.markdown("""
<h2 style='text-align:center;'>📊 Skill Retention Prediction Tool</h2>
<p style='text-align:center; font-size:16px; color:gray;'>
Enter employee training details to predict <b>Skill Retention Score</b>
</p>
""", unsafe_allow_html=True)


st.divider()

# -------------------- LOAD DATA --------------------
df = pd.read_csv("Final_dataset.csv")

# Handle missing values
num_cols = df.select_dtypes(include=['float64', 'int64']).columns
for col in num_cols:
    df[col] = df[col].fillna(df[col].mean())

# One-hot encoding
df = pd.get_dummies(df, columns=['training_type', 'learning_style'], drop_first=True)

# -------------------- MODEL TRAINING --------------------
X = df.drop("retention_score", axis=1)
y = df["retention_score"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

model = LinearRegression()
model.fit(X_train_scaled, y_train)

# -------------------- USER INPUT FORM --------------------
st.subheader("🧑‍💼 Employee Training Details")

hours_practiced = st.number_input("Hours Practiced", min_value=0, max_value=100)
projects_completed = st.number_input("Projects Completed", min_value=0, max_value=20)

motivation_level = st.slider("Motivation Level (1–10)", 1, 10, 5)
assessment_score = st.number_input("Assessment Score", min_value=0, max_value=100)

mentorship_quality = st.slider("Mentorship Quality (1–10)", 1, 10, 5)

session_attendance = st.number_input("Session Attendance (%)", min_value=0.0, max_value=100.0)
prior_experience = st.number_input("Prior Experience (Years)", min_value=0, max_value=20)

training_type = st.selectbox(
    "Training Type",
    ["Offline", "Online"]
)

learning_style = st.selectbox(
    "Learning Style",
    ["Auditory", "Visual", "Kinesthetic"]
)

# -------------------- PREPARE INPUT --------------------
if st.button("🔍 Predict Retention Score"):
    input_data = {
        "hours_practiced": hours_practiced,
        "projects_completed": projects_completed,
        "motivation_level": motivation_level,
        "assessment_score": assessment_score,
        "mentorship_quality": mentorship_quality,
        "session_attendance": session_attendance,
        "prior_experience": prior_experience,
        "training_type_Online": 1 if training_type == "Online" else 0,
        "learning_style_Kinesthetic": 1 if learning_style == "Kinesthetic" else 0,
        "learning_style_Visual": 1 if learning_style == "Visual" else 0,
    }

    input_df = pd.DataFrame([input_data])
    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)[0]

    st.success(f"✅ Predicted Skill Retention Score: **{prediction:.2f}**")

    if prediction >= 75:
        st.info("🌟 High retention likelihood")
    elif prediction >= 50:
        st.warning("⚠️ Moderate retention – improvement needed")
    else:
        st.error("🚨 Low retention risk")
