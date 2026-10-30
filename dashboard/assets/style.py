def load_css():
    return """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background-color: #0B0E14;
        color: #E8EAF0;
    }

    [data-testid="stSidebar"] {
        background-color: #0F131B;
        border-right: 1px solid #232838;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }

    h1, h2, h3 {
        font-weight: 700;
        color: #F4F6FA;
        letter-spacing: -0.02em;
    }

    p, span, div { color: #E8EAF0; }

    .section-divider {
        border-top: 1px solid #232838;
        margin: 2rem 0 1.5rem 0;
    }

    .kpi-card {
        background-color: #141821;
        border: 1px solid #232838;
        border-left: 3px solid var(--accent, #4FD1C5);
        border-radius: 6px;
        padding: 1.2rem 1.4rem;
        height: 100%;
    }
    .kpi-label {
        font-size: 0.75rem;
        color: #8A93A6;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 0.5rem;
    }
    .kpi-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.9rem;
        font-weight: 600;
        color: #F4F6FA;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #8A93A6;
        margin-top: 0.4rem;
    }

    .badge-fraud {
        background-color: rgba(242, 84, 91, 0.12);
        color: #F2545B;
        border: 1px solid rgba(242, 84, 91, 0.35);
        padding: 0.3rem 0.8rem;
        border-radius: 4px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .badge-safe {
        background-color: rgba(62, 207, 142, 0.12);
        color: #3ECF8E;
        border: 1px solid rgba(62, 207, 142, 0.35);
        padding: 0.3rem 0.8rem;
        border-radius: 4px;
        font-size: 0.85rem;
        font-weight: 600;
    }

    .stButton>button {
        background-color: #4FD1C5;
        color: #0B0E14;
        border: none;
        border-radius: 5px;
        font-weight: 600;
        padding: 0.5rem 1.3rem;
    }
    .stButton>button:hover {
        background-color: #3DBFB2;
        color: #0B0E14;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #232838;
        border-radius: 6px;
    }
    </style>
    """