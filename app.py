import streamlit as st
import pandas as pd
import joblib

# Load trained model
model, features = joblib.load("../model/model.pkl")

st.title("Prediction of Student Academic Performance")

st.subheader("Enter Student Academic Details")

attendance = st.slider("Attendance (%)", 50, 100, 75)

maths = st.number_input("Engineering Mathematics Marks", 0, 100, 45)
ds = st.number_input("Data Structures Marks", 0, 100, 45)
os = st.number_input("Operating Systems Marks", 0, 100, 45)
cn = st.number_input("Computer Networks Marks", 0, 100, 45)
dbms = st.number_input("Database Management Marks", 0, 100, 45)

assignment = st.number_input("Assignment Marks", 0, 100, 70)
reading = st.slider("Reading Time (hrs/day)", 0.0, 5.0, 1.5)
writing = st.slider("Writing Time (hrs/day)", 0.0, 5.0, 1.0)

# Prepare input dataframe
input_data = pd.DataFrame([[
    attendance,
    maths,
    ds,
    os,
    cn,
    dbms,
    assignment,
    reading,
    writing
]], columns=features)

# Prediction
if st.button("Predict CGPA"):
    predicted_cgpa = model.predict(input_data)[0]
    st.success(f" Predicted CGPA: {predicted_cgpa:.2f}")

    # Feature importance
    importance_df = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_
    })

    # Subject-wise improvement suggestion
    subjects = {
        "Engineering_Mathematics_Marks": maths,
        "Data_Structures_Marks": ds,
        "Operating_Systems_Marks": os,
        "Computer_Networks_Marks": cn,
        "Database_Management_Marks": dbms
    }

    weak_subjects = [sub for sub, mark in subjects.items() if mark < 60]

    if weak_subjects:
        priority = importance_df[
            importance_df["Feature"].isin(weak_subjects)
        ].sort_values(by="Importance", ascending=False)

        st.warning(" Subjects to Improve :")
        for sub in priority["Feature"]:
            st.write("➡️", sub.replace("_Marks", "").replace("_", " "))
    else:
        st.success(" Great! No weak subjects detected.")