import streamlit as st
import pandas as pd
import numpy as np
from utils import (inject_dark_theme, load_model, load_test_data,
                    get_amount_time_stats, MODEL_NAMES, DATA_DIR)

st.set_page_config(page_title="Fraud Prediction", page_icon="⚠️", layout="wide")
inject_dark_theme()
st.title("⚠️ Fraud Prediction Panel")

X_test, y_test = load_test_data()
if X_test is None:
    st.error("Test data not found. Run preProcessing.ipynb first.")
    st.stop()

feature_cols = X_test.columns.tolist()
stats = get_amount_time_stats()

model_choice = st.selectbox("Select Model", MODEL_NAMES, index=2)
model = load_model(model_choice)

st.subheader("Load a Sample Transaction (optional)")
col_a, col_b = st.columns(2)
if col_a.button("🎲 Load Random Genuine Sample"):
    row = X_test[y_test == 0].sample(1)
    st.session_state["sample_row"] = row
if col_b.button("🚨 Load Random Fraud Sample"):
    row = X_test[y_test == 1].sample(1)
    st.session_state["sample_row"] = row

sample = st.session_state.get("sample_row")

st.divider()
st.subheader("Transaction Details")

col1, col2 = st.columns(2)
default_amount = float(sample["Amount_scaled"].values[0] * stats["amount_std"] + stats["amount_mean"]) if sample is not None else 50.0
amount = col1.number_input("Transaction Amount ($)", min_value=0.0, value=round(default_amount, 2))
hour = col2.slider("Hour of Day", 0, 23, 12)

with st.expander("Advanced: PCA Behavioural Features (V1–V28)"):
    st.caption("These are anonymized features from the original dataset. Defaults are dataset medians.")
    v_values = {}
    cols = st.columns(4)
    v_cols = [c for c in feature_cols if c.startswith("V")]
    for i, vcol in enumerate(v_cols):
        default_val = float(sample[vcol].values[0]) if sample is not None else float(X_test[vcol].median())
        v_values[vcol] = cols[i % 4].number_input(vcol, value=round(default_val, 4), format="%.4f", key=vcol)

threshold = st.slider("Fraud Probability Threshold", 0.0, 1.0, 0.5, 0.01)

if st.button("🔍 Predict", use_container_width=True):
    amount_scaled = (amount - stats["amount_mean"]) / stats["amount_std"]
    time_seconds = hour * 3600
    time_scaled = (time_seconds - stats["time_mean"]) / stats["time_std"]

    input_dict = {**v_values, "Amount_scaled": amount_scaled, "Time_scaled": time_scaled}
    input_df = pd.DataFrame([input_dict])[feature_cols]  # enforce correct column order

    proba = model.predict_proba(input_df)[0][1]
    prediction = "FRAUD" if proba >= threshold else "GENUINE"

    st.divider()
    r1, r2 = st.columns(2)
    r1.metric("Fraud Probability", f"{proba*100:.2f}%")
    if prediction == "FRAUD":
        r2.error(f"🚨 Prediction: {prediction}")
    else:
        r2.success(f"✅ Prediction: {prediction}")

    if sample is not None:
        actual = "FRAUD" if y_test.loc[sample.index[0]] == 1 else "GENUINE"
        st.caption(f"Actual label for loaded sample: **{actual}**")