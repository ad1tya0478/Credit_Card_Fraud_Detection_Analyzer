import streamlit as st
import plotly.express as px
from utils import inject_dark_theme, load_cleaned_data, load_model_comparison

st.set_page_config(page_title="Fraud Detection Analyzer", page_icon="💳", layout="wide")
inject_dark_theme()

st.title("💳 Credit Card Fraud Detection Analyzer")
st.caption("ML-based system for identifying potentially fraudulent transactions")

df = load_cleaned_data()

total_txn = len(df)
fraud_txn = int(df["Class"].sum())
genuine_txn = total_txn - fraud_txn
fraud_rate = (fraud_txn / total_txn) * 100

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Transactions", f"{total_txn:,}")
c2.metric("Genuine", f"{genuine_txn:,}")
c3.metric("Fraudulent", f"{fraud_txn:,}")
c4.metric("Fraud Rate", f"{fraud_rate:.3f}%")

st.divider()

col1, col2 = st.columns(2)

with col1:
    st.subheader("Class Distribution")
    class_counts = df["Class"].value_counts().rename({0: "Genuine", 1: "Fraud"})
    fig = px.pie(values=class_counts.values, names=class_counts.index,
                 color=class_counts.index,
                 color_discrete_map={"Genuine": "#2ecc71", "Fraud": "#e74c3c"},
                 hole=0.4)
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e6e6e6")
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Transactions by Hour")
    hourly = df.groupby(["Hour", "Class"]).size().reset_index(name="Count")
    hourly["Class"] = hourly["Class"].map({0: "Genuine", 1: "Fraud"})
    fig = px.bar(hourly, x="Hour", y="Count", color="Class", barmode="group",
                 color_discrete_map={"Genuine": "#2ecc71", "Fraud": "#e74c3c"})
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                       font_color="#e6e6e6")
    st.plotly_chart(fig, use_container_width=True)

st.divider()

st.subheader("Model Performance Snapshot")
results = load_model_comparison()
if results is not None:
    best_model = results["f1_score"].astype(float).idxmax()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Best Model", best_model)
    m2.metric("Precision", results.loc[best_model, "precision"])
    m3.metric("Recall", results.loc[best_model, "recall"])
    m4.metric("ROC-AUC", results.loc[best_model, "roc_auc"])
    st.dataframe(results, use_container_width=True)
else:
    st.warning("No model comparison data found. Run evaluation.ipynb first.")

st.divider()
st.info("Use the sidebar to explore transactions, test fraud prediction, or view detailed model performance.")