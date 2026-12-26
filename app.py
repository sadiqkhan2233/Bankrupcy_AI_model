import streamlit as st
import pandas as pd
import joblib

saved = joblib.load("model.pkl")
model, threshold = saved["model"], saved["threshold"]

st.title("Bankruptcy Risk Screening (Practice)")
file = st.file_uploader("Upload a CSV of financial ratios", type="csv")

if file:
    df = pd.read_csv(file)
    X = df[model.feature_names_in_]
    score = model.predict_proba(X)[:, 1]
    st.dataframe(pd.DataFrame({
        "Risk score": score,
        "Result": ["Check" if s >= threshold else "Not flagged" for s in score],
    }))
