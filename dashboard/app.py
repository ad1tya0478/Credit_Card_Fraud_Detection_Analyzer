import streamlit as st
import plotly.express as px
from utils import (inject_dark_theme, ensure_files, load_cleaned_data, load_test_data,
                   load_model_metrics, load_threshold_results, load_thresholds,
                   style_fig, COLORS)

st.set_page_config(page_title="Fraud Detection Analyzer", page_icon="💳", layout="wide")
inject_dark_theme()

ensure_files("Data/creditcard_cleaned.csv", "Data/X_test.csv", "Data/y_test.csv",
             "models/feature_columns.pkl", "models/thresholds.json",
             "results/model_metrics.csv", "results/threshold_results.csv")

st.title("💳 Credit Card Fraud Detection Analyzer")
st.caption("ML-based system for flagging potentially fraudulent card transactions")

df = load_cleaned_data()
total = len(df)
fraud = int(df["Class"].sum())

c1, c2, c3, c4 = st.columns(4)
c1.metric("Transactions (after dedup)", f"{total:,}")
c2.metric("Genuine", f"{total - fraud:,}")
c3.metric("Fraudulent", f"{fraud:,}")
c4.metric("Fraud rate", f"{fraud / total * 100:.3f}%")

st.divider()
left, right = st.columns(2)

with left:
    st.subheader("Class distribution")
    counts = df["Class"].map({0: "Genuine", 1: "Fraud"}).value_counts()
    fig = px.pie(values=counts.values, names=counts.index, hole=0.45,
                 color=counts.index, color_discrete_map=COLORS)
    st.plotly_chart(style_fig(fig, 380))

with right:
    st.subheader("Transactions by hour offset")
    hourly = df.assign(Class=df["Class"].map({0: "Genuine", 1: "Fraud"})) \
               .groupby(["Hour", "Class"]).size().reset_index(name="Count")
    fig = px.bar(hourly, x="Hour", y="Count", color="Class", barmode="group",
                 color_discrete_map=COLORS, log_y=True)
    st.plotly_chart(style_fig(fig, 380))
    st.caption("Hour = hours since the first transaction, mod 24 (not wall-clock time). Log scale so fraud bars are visible.")

st.divider()
st.subheader("Final model")

info = load_thresholds()
final_label = info["final_model"]
metrics = load_model_metrics()
thr = load_threshold_results()

m = metrics[metrics["model"] == final_label].iloc[0]
t = thr[(thr["model"] == final_label) & (thr["rule"] == "recall-target")].iloc[0]
_, y_test = load_test_data()

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Model", final_label)
k2.metric("Precision", f"{t['precision']:.3f}")
k3.metric("Recall", f"{t['recall']:.3f}")
k4.metric("PR-AUC", f"{m['pr_auc']:.3f}")
k5.metric("ROC-AUC", f"{m['roc_auc']:.3f}")

tp, fn, fp = int(t["TP"]), int(t["FN"]), int(t["FP"])
st.info(f"On the held-out test set ({len(y_test):,} transactions, {int(y_test.sum())} fraud) "
        f"the decision rule *{info['final_rule']}* (threshold {info['final_threshold']:.3f}) caught "
        f"{tp} of {tp + fn} frauds and raised {fp} false alarms.")
st.caption("Use the sidebar pages to explore transactions, test predictions, and see detailed model performance.")