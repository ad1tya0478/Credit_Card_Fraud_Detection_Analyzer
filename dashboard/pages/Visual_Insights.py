import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score
from utils import inject_dark_theme, load_model, load_test_data, load_model_comparison, MODEL_NAMES

st.set_page_config(page_title="Visual Insights", page_icon="📊", layout="wide")
inject_dark_theme()
st.title("📊 Model Performance & Visual Insights")

X_test, y_test = load_test_data()
if X_test is None:
    st.error("Test data not found. Run preProcessing.ipynb first.")
    st.stop()

results = load_model_comparison()

st.subheader("Metric Comparison Across Models")
if results is not None:
    results_plot = results.reset_index().rename(columns={"index": "Model"})
    melted = results_plot.melt(id_vars="Model", value_vars=["precision", "recall", "f1_score", "roc_auc"],
                                var_name="Metric", value_name="Score")
    fig = px.bar(melted, x="Model", y="Score", color="Metric", barmode="group")
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e6e6e6")
    st.plotly_chart(fig, use_container_width=True)
else:
    st.warning("Run evaluation.ipynb to generate model_comparison.json")

st.divider()
st.subheader("Confusion Matrix")
selected_model = st.selectbox("Select Model", MODEL_NAMES, index=2)
model = load_model(selected_model)
y_pred = model.predict(X_test)
cm = confusion_matrix(y_test, y_pred)

fig_cm = go.Figure(data=go.Heatmap(
    z=cm, x=["Predicted Genuine", "Predicted Fraud"], y=["Actual Genuine", "Actual Fraud"],
    colorscale="Reds", text=cm, texttemplate="%{text}", showscale=False
))
fig_cm.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e6e6e6", height=400)
st.plotly_chart(fig_cm, use_container_width=True)

st.divider()
st.subheader("ROC Curve Comparison")
fig_roc = go.Figure()
for name in MODEL_NAMES:
    m = load_model(name)
    proba = m.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} (AUC={auc:.3f})"))
fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Guess",
                              line=dict(dash="dash", color="gray")))
fig_roc.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
                       paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e6e6e6")
st.plotly_chart(fig_roc, use_container_width=True)