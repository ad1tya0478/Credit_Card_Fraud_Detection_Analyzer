from pathlib import Path
import pandas as pd
import joblib
import json
import streamlit as st

# Resolve project root from this file's location — works regardless of launch directory
DASHBOARD_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DASHBOARD_DIR.parent
DATA_DIR = PROJECT_ROOT / "Data"
MODELS_DIR = PROJECT_ROOT / "models"

MODEL_FILES = {
    "Logistic Regression": "logistic_regression_model.pkl",
    "Decision Tree": "decision_tree_model.pkl",
    "Random Forest": "random_forest_model.pkl",
}
MODEL_NAMES = list(MODEL_FILES.keys())


@st.cache_data
def load_cleaned_data():
    path = DATA_DIR / "creditcard_cleaned.csv"
    if not path.exists():
        st.error(f"Dataset not found at `{path}`. Run data-cleaning.ipynb first.")
        st.stop()
    df = pd.read_csv(path)
    if "Hour" not in df.columns and "Time" in df.columns:
        df["Hour"] = (df["Time"] // 3600) % 24
    return df


@st.cache_data
def load_test_data():
    xp, yp = DATA_DIR / "X_test.csv", DATA_DIR / "y_test.csv"
    if not xp.exists() or not yp.exists():
        return None, None
    return pd.read_csv(xp), pd.read_csv(yp).squeeze()


@st.cache_resource
def load_model(name):
    path = MODELS_DIR / MODEL_FILES[name]
    if not path.exists():
        st.error(f"Model `{name}` not found at `{path}`. Run model_training.ipynb first.")
        st.stop()
    return joblib.load(path)


@st.cache_data
def load_model_comparison():
    path = MODELS_DIR / "model_comparison.json"
    if not path.exists():
        return None
    with open(path) as f:
        return pd.DataFrame(json.load(f)).T


@st.cache_data
def get_amount_time_stats():
    """Manually derive scaling stats from the cleaned data (robust, no dependency
    on the shared scaler.pkl object)."""
    path = DATA_DIR / "creditcard_cleaned.csv"
    df = pd.read_csv(path)
    return {
        "amount_mean": df["Amount"].mean(), "amount_std": df["Amount"].std(),
        "time_mean": df["Time"].mean(), "time_std": df["Time"].std(),
    }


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
        .stButton>button:hover { background-color: #e74c3c; }
        </style>
    """, unsafe_allow_html=True)