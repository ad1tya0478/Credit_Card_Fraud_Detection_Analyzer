from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st
from huggingface_hub import hf_hub_download

# Paths resolved from this file, so launch directory doesn't matter
DASHBOARD_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DASHBOARD_DIR.parent
DATA_DIR = PROJECT_ROOT / "Data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

FAMILY_NAMES = {"logreg": "Logistic Regression", "tree": "Decision Tree", "forest": "Random Forest"}
STRATEGY_NAMES = {"baseline": "Baseline", "weighted": "Class-weighted", "smote": "SMOTE"}
COLORS = {"Genuine": "#2ecc71", "Fraud": "#e74c3c"}

# Which notebook produces which file (used for friendly error messages)
SOURCE_NOTEBOOK = {
    "Data/creditcard_cleaned.csv": "data-cleaning.ipynb",
    "Data/X_test.csv": "preProcessing.ipynb",
    "Data/y_test.csv": "preProcessing.ipynb",
    "models/amount_scaler.pkl": "preProcessing.ipynb",
    "models/time_scaler.pkl": "preProcessing.ipynb",
    "models/feature_columns.pkl": "model_training.ipynb",
    "results/cv_results.csv": "model_training.ipynb",
    "models/thresholds.json": "evaluation.ipynb",
    "models/final_model.pkl": "evaluation.ipynb",
    "results/model_metrics.csv": "evaluation.ipynb",
    "results/threshold_results.csv": "evaluation.ipynb",
}

HF_REPO_ID = "aditya0810/credit_card"

def get_data_file(filename):
    return hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=filename,
        repo_type="dataset"
    )


def ensure_files(*relative_paths):
    """Stop the page with a clear message if any required artifact is missing."""
    missing = [p for p in relative_paths if not (PROJECT_ROOT / p).exists()]
    if missing:
        st.error("Some required files are missing. Run the notebooks that create them:")
        for p in missing:
            st.write(f"- `{p}` → run **{SOURCE_NOTEBOOK.get(p, 'the earlier notebooks')}**")
        st.stop()


def pretty_name(key):
    family, strategy = key.split("_")
    return f"{FAMILY_NAMES[family]} ({STRATEGY_NAMES[strategy]})"


def notebook_label(key):
    """The label evaluation.ipynb uses, e.g. 'Random Forest (smote)'."""
    family, strategy = key.split("_")
    return f"{FAMILY_NAMES[family]} ({strategy})"


def available_model_keys():
    keys = []
    for p in sorted(MODELS_DIR.glob("*_model.pkl")):
        key = p.stem[: -len("_model")]
        parts = key.split("_")
        if len(parts) == 2 and parts[0] in FAMILY_NAMES and parts[1] in STRATEGY_NAMES:
            keys.append(key)
    return keys


@st.cache_data(ttl=3600)
def load_cleaned_data():
    path = get_data_file("creditcard_cleaned.csv")
    df = pd.read_csv(path)
    df["Hour"] = (df["Time"] // 3600) % 24
    return df



@st.cache_resource
def load_feature_columns():
    return joblib.load(MODELS_DIR / "feature_columns.pkl")


@st.cache_data(ttl=3600)
def load_test_data():
    X = pd.read_csv(get_data_file("X_test.csv"))[load_feature_columns()]
    y = pd.read_csv(get_data_file("y_test.csv"))["Class"]
    return X, y


@st.cache_resource
def load_scalers():
    return joblib.load(MODELS_DIR / "amount_scaler.pkl"), joblib.load(MODELS_DIR / "time_scaler.pkl")


@st.cache_resource
def load_model(key):
    return joblib.load(MODELS_DIR / f"{key}_model.pkl")


@st.cache_data
def test_probas(key):
    X_test, _ = load_test_data()
    return load_model(key).predict_proba(X_test)[:, 1]


@st.cache_data
def load_cv_results():
    return pd.read_csv(RESULTS_DIR / "cv_results.csv", index_col=0)


@st.cache_data
def load_model_metrics():
    return pd.read_csv(RESULTS_DIR / "model_metrics.csv")


@st.cache_data
def load_threshold_results():
    return pd.read_csv(RESULTS_DIR / "threshold_results.csv")


@st.cache_data
def load_thresholds():
    with open(MODELS_DIR / "thresholds.json") as f:
        return json.load(f)


def default_threshold(key, info):
    """Tuned recall-target threshold from evaluation.ipynb if one exists, else 0.5."""
    if key == info.get("final_model_key"):
        t = info["final_threshold"]
    else:
        entry = info.get("all_models", {}).get(notebook_label(key))
        t = entry["recall_target"] if entry else 0.5
    return min(max(float(t), 0.0), 1.0)


def style_fig(fig, height=None):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#e6e6e6", margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    if height:
        fig.update_layout(height=height)
    return fig


def inject_dark_theme():
    st.markdown("""
        <style>
        .stApp { background-color: #0e1117; color: #e6e6e6; }
        section[data-testid="stSidebar"] { background-color: #161b22; }
        div[data-testid="stMetric"] {
            background-color: #161b22; border: 1px solid #30363d;
            border-radius: 10px; padding: 15px;
        }
        h1, h2, h3 { color: #f0f2f6; }
        .stButton>button {
            background-color: #c0392b; color: white; border-radius: 8px;
            border: none; font-weight: 600;
        }
        .stButton>button:hover { background-color: #e74c3c; color: white; }
        </style>
    """, unsafe_allow_html=True)