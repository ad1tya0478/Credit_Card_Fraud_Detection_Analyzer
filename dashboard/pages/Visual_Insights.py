import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve
from utils import (inject_dark_theme, ensure_files, load_test_data, load_cv_results,
                   load_model_metrics, load_threshold_results, load_thresholds,
                   available_model_keys, pretty_name, notebook_label, default_threshold,
                   test_probas, style_fig)

st.set_page_config(page_title="Visual Insights", page_icon="📊", layout="wide")
inject_dark_theme()
st.title("📊 Model Performance & Visual Insights")

ensure_files("Data/X_test.csv", "Data/y_test.csv", "models/feature_columns.pkl", "models/thresholds.json",
             "results/cv_results.csv", "results/model_metrics.csv", "results/threshold_results.csv")

X_test, y_test = load_test_data()
cv = load_cv_results()
metrics = load_model_metrics()
thr_df = load_threshold_results()
info = load_thresholds()
n_fraud = int(y_test.sum())

# ---------- 1. Cross-validation ----------
st.subheader("1. Cross-validation comparison (training data, 5-fold)")
cv_plot = cv.reset_index().melt(id_vars="model", value_vars=["pr_auc", "precision", "recall", "f1"],
                                var_name="Metric", value_name="Score")
cv_plot["model"] = cv_plot["model"].map(pretty_name)
fig = px.bar(cv_plot, x="model", y="Score", color="Metric", barmode="group")
fig.update_layout(xaxis_title=None)
st.plotly_chart(style_fig(fig, 450))
st.caption("Precision/recall/F1 here use the default 0.5 threshold; PR-AUC is threshold-free and was used to pick the winner.")
st.dataframe(cv)

# ---------- 2. Test-set comparison ----------
st.divider()
st.subheader("2. Test-set comparison of the best model per family")
fig = go.Figure()
fig.add_bar(x=metrics["model"], y=metrics["pr_auc"], name="PR-AUC",
            error_y=dict(type="data", symmetric=False,
                         array=metrics["pr_auc_hi"] - metrics["pr_auc"],
                         arrayminus=metrics["pr_auc"] - metrics["pr_auc_lo"]))
fig.add_bar(x=metrics["model"], y=metrics["roc_auc"], name="ROC-AUC")
fig.update_layout(barmode="group", yaxis_range=[0, 1.05])
st.plotly_chart(style_fig(fig, 400))
st.caption(f"Error bars on PR-AUC are 95% bootstrap intervals. The test set has only {n_fraud} fraud cases, so intervals are wide.")

# ---------- 3. PR and ROC curves ----------
st.divider()
st.subheader("3. Precision–Recall and ROC curves (test set)")
cv_f = cv.copy()
cv_f["family"] = cv_f.index.str.split("_").str[0]
best_keys = cv_f.groupby("family")["pr_auc"].idxmax().tolist()

fig_pr, fig_roc = go.Figure(), go.Figure()
for key in best_keys:
    p = test_probas(key)
    prec, rec, _ = precision_recall_curve(y_test, p)
    fpr, tpr, _ = roc_curve(y_test, p)
    fig_pr.add_trace(go.Scatter(x=rec, y=prec, mode="lines", name=pretty_name(key)))
    fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=pretty_name(key)))
fig_pr.add_hline(y=n_fraud / len(y_test), line_dash="dash", line_color="gray",
                 annotation_text="Random guess")
fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess",
                             line=dict(dash="dash", color="gray")))
fig_pr.update_layout(xaxis_title="Recall", yaxis_title="Precision", title="Precision–Recall")
fig_roc.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate", title="ROC")
a, b = st.columns(2)
a.plotly_chart(style_fig(fig_pr, 420))
b.plotly_chart(style_fig(fig_roc, 420))
st.caption("For heavily imbalanced data the PR curve is more informative than ROC: ROC curves look good even when precision is poor.")

# ---------- 4. Confusion matrix + thresholds ----------
st.divider()
st.subheader("4. Confusion matrix and decision threshold")
keys = available_model_keys()
final_key = info.get("final_model_key")
sel = st.selectbox("Model", keys, format_func=pretty_name,
                   index=keys.index(final_key) if final_key in keys else 0)
default_thr = default_threshold(sel, info)
thr = st.slider("Threshold", 0.0, 1.0, value=default_thr, step=0.001, key=f"cm_thr_{sel}")

proba = test_probas(sel)
pred = (proba >= thr).astype(int)
cm = confusion_matrix(y_test, pred, labels=[0, 1])
tn, fp, fn, tp = cm.ravel()
precision = tp / (tp + fp) if tp + fp else 0.0
recall = tp / (tp + fn) if tp + fn else 0.0
f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

left, right = st.columns([3, 2])
with left:
    fig = go.Figure(go.Heatmap(
        z=cm, x=["Predicted genuine", "Predicted fraud"], y=["Actual genuine", "Actual fraud"],
        colorscale="Reds", text=cm, texttemplate="%{text}", showscale=False))
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(style_fig(fig, 380))
with right:
    st.metric("Precision", f"{precision:.3f}")
    st.metric("Recall", f"{recall:.3f}")
    st.metric("F1", f"{f1:.3f}")
    st.caption(f"Caught {tp} of {tp + fn} frauds · {fp} false alarms")

saved = thr_df[thr_df["model"] == notebook_label(sel)]
if not saved.empty:
    st.markdown("**Saved threshold results from evaluation.ipynb**")
    cols = ["rule", "threshold", "precision", "recall", "f1", "TP", "FP", "FN"]
    st.dataframe(saved[cols].round(4), hide_index=True)