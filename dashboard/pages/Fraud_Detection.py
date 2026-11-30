import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from utils import (inject_dark_theme, ensure_files, load_test_data, load_feature_columns,
                   load_scalers, load_model, load_thresholds, available_model_keys,
                   pretty_name, default_threshold, style_fig)

st.set_page_config(page_title="Fraud Prediction", page_icon="⚠️", layout="wide")
inject_dark_theme()
st.title("⚠️ Fraud Prediction Panel")

ensure_files("Data/X_test.csv", "Data/y_test.csv", "models/feature_columns.pkl",
             "models/amount_scaler.pkl", "models/time_scaler.pkl", "models/thresholds.json")

X_test, y_test = load_test_data()
feature_cols = load_feature_columns()
amount_scaler, time_scaler = load_scalers()
info = load_thresholds()
v_cols = [c for c in feature_cols if c.startswith("V")]

keys = available_model_keys()
if not keys:
    st.error("No trained models found in /models. Run model_training.ipynb first.")
    st.stop()

final_key = info.get("final_model_key")
model_key = st.selectbox("Model", keys, format_func=pretty_name,
                         index=keys.index(final_key) if final_key in keys else 0)
if model_key == final_key:
    st.caption("✅ This is the final model selected in evaluation.ipynb.")
model = load_model(model_key)

# ---- widget defaults live in session_state (so sample loading actually updates inputs) ----
defaults = {"in_amount": 50.0, "in_day": 0, "in_hour": 12,
            **{f"in_{c}": float(X_test[c].median()) for c in v_cols}}
for k, v in defaults.items():
    st.session_state.setdefault(k, v)


def load_sample(label):
    row = X_test[y_test == label].sample(1)
    st.session_state["sample_idx"] = int(row.index[0])
    for c in v_cols:
        st.session_state[f"in_{c}"] = float(row[c].iloc[0])
    amt = amount_scaler.inverse_transform([[row["Amount_scaled"].iloc[0]]])[0][0]
    sec = time_scaler.inverse_transform([[row["Time_scaled"].iloc[0]]])[0][0]
    st.session_state["in_amount"] = max(0.0, round(float(amt), 2))
    st.session_state["in_day"] = min(1, int(sec // 86400))
    st.session_state["in_hour"] = int((sec % 86400) // 3600)


st.subheader("Load a real test-set transaction (optional)")
b1, b2 = st.columns(2)
b1.button("🎲 Random genuine transaction", on_click=load_sample, args=(0,))
b2.button("🚨 Random fraud transaction", on_click=load_sample, args=(1,))
if "sample_idx" in st.session_state:
    actual = "FRAUD" if y_test.loc[st.session_state["sample_idx"]] == 1 else "GENUINE"
    st.caption(f"Loaded test transaction #{st.session_state['sample_idx']} — actual label: **{actual}** "
               "(editing the values below means this label no longer applies).")

st.divider()
st.subheader("Transaction details")
c1, c2, c3 = st.columns(3)
amount = c1.number_input("Amount", min_value=0.0, step=1.0, format="%.2f", key="in_amount")
day = c2.selectbox("Day (dataset spans 2 days)", [0, 1], format_func=lambda d: f"Day {d + 1}", key="in_day")
hour = c3.slider("Hour of day", 0, 23, key="in_hour")

with st.expander("Advanced: anonymized behavioural features (V1–V28)"):
    st.caption("PCA components from the original dataset — no real-world meaning. Defaults are test-set medians.")
    cols = st.columns(4)
    for i, c in enumerate(v_cols):
        cols[i % 4].number_input(c, step=0.1, format="%.4f", key=f"in_{c}")

default_thr = default_threshold(model_key, info)
threshold = st.slider("Decision threshold", 0.0, 1.0, value=default_thr, step=0.001,
                      key=f"thr_{model_key}",
                      help="Tuned on cross-validated training predictions in evaluation.ipynb when available; otherwise 0.5.")
st.caption(f"Default for this model: {default_thr:.3f}. Final-model rule: {info['final_rule']}.")

if st.button("🔍 Predict", type="primary"):
    seconds = float((day * 24 + hour) * 3600)
    row = {c: st.session_state[f"in_{c}"] for c in v_cols}
    row["Amount_scaled"] = float(amount_scaler.transform(pd.DataFrame({"Amount": [amount]}))[0][0])
    row["Time_scaled"] = float(time_scaler.transform(pd.DataFrame({"Time": [seconds]}))[0][0])
    X_in = pd.DataFrame([row])[feature_cols]

    proba = float(model.predict_proba(X_in)[0][1])
    is_fraud = proba >= threshold

    st.divider()
    g, r = st.columns([1, 1])
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=proba * 100, number={"suffix": "%"},
        title={"text": "Fraud probability"},
        gauge={"axis": {"range": [0, 100]},
               "bar": {"color": "#e74c3c" if is_fraud else "#2ecc71"},
               "threshold": {"line": {"color": "white", "width": 3}, "value": threshold * 100}}))
    g.plotly_chart(style_fig(fig, 300))
    with r:
        st.write("")
        if is_fraud:
            st.error("🚨 Flagged as FRAUD — send for analyst review")
        else:
            st.success("✅ Predicted GENUINE")
        st.metric("Probability", f"{proba * 100:.2f}%")
        st.caption(f"Threshold used: {threshold:.3f} (white line on the gauge)")