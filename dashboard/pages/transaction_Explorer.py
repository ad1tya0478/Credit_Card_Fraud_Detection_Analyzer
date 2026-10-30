import streamlit as st
import plotly.express as px
from utils import inject_dark_theme, load_cleaned_data

st.set_page_config(page_title="Transaction Explorer", page_icon="🔍", layout="wide")
inject_dark_theme()
st.title("🔍 Transaction Explorer")

df = load_cleaned_data()

st.sidebar.header("Filters")
class_filter = st.sidebar.selectbox("Transaction Type", ["All", "Genuine", "Fraud"])
amount_range = st.sidebar.slider(
    "Amount Range", float(df["Amount"].min()), float(df["Amount"].max()),
    (float(df["Amount"].min()), float(df["Amount"].max()))
)
hour_range = st.sidebar.slider("Hour of Day", 0, 23, (0, 23))
max_rows = st.sidebar.number_input("Max rows to display", 10, 5000, 200)

filtered = df.copy()
if class_filter == "Genuine":
    filtered = filtered[filtered["Class"] == 0]
elif class_filter == "Fraud":
    filtered = filtered[filtered["Class"] == 1]

filtered = filtered[
    (filtered["Amount"] >= amount_range[0]) & (filtered["Amount"] <= amount_range[1]) &
    (filtered["Hour"] >= hour_range[0]) & (filtered["Hour"] <= hour_range[1])
]

c1, c2, c3 = st.columns(3)
c1.metric("Matching Transactions", f"{len(filtered):,}")
c2.metric("Fraud in Selection", f"{int(filtered['Class'].sum()):,}")
c3.metric("Avg Amount", f"${filtered['Amount'].mean():.2f}" if len(filtered) else "$0.00")

st.divider()
st.subheader(f"Showing first {min(max_rows, len(filtered))} of {len(filtered):,} matching rows")
st.dataframe(filtered.head(max_rows), use_container_width=True)

if len(filtered) > 0:
    fig = px.histogram(filtered, x="Amount", color=filtered["Class"].map({0: "Genuine", 1: "Fraud"}),
                        nbins=50, color_discrete_map={"Genuine": "#2ecc71", "Fraud": "#e74c3c"})
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e6e6e6")
    st.plotly_chart(fig, use_container_width=True)

st.download_button("Download Filtered Data as CSV", filtered.to_csv(index=False),
                    "filtered_transactions.csv", "text/csv")