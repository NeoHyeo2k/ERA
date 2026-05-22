import streamlit as st

from utils.config import APP_NAME, RISK_COLORS


def configure_page(title: str):
    st.set_page_config(page_title=f"{title} | ERA", page_icon="ERA", layout="wide")
    inject_css()


def inject_css():
    st.markdown(
        """
        <style>
        :root {
            --era-ink: #162033;
            --era-muted: #667085;
            --era-border: #d9e2ec;
            --era-panel: #ffffff;
            --era-page: #f5f7fa;
            --era-blue: #1455d9;
            --era-teal: #0f766e;
            --era-amber: #b54708;
            --era-red: #b42318;
        }
        .stApp {
            background: var(--era-page);
            color: var(--era-ink);
        }
        [data-testid="stSidebar"] {
            background: #101828;
        }
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] span {
            color: #f2f4f7;
        }
        [data-testid="stSidebar"] hr {
            border-color: #263244;
        }
        [data-testid="stSidebar"] button {
            background: #2563eb;
            border: 1px solid #3b82f6;
            color: #ffffff;
            font-weight: 700;
        }
        [data-testid="stSidebar"] button p,
        [data-testid="stSidebar"] button span {
            color: #ffffff;
        }
        [data-testid="stSidebar"] div[data-testid="stMetric"] {
            background: #ffffff;
            border-color: #d9e2ec;
        }
        [data-testid="stSidebar"] div[data-testid="stMetricLabel"] p {
            color: #475467 !important;
            opacity: 1 !important;
        }
        [data-testid="stSidebar"] div[data-testid="stMetricLabel"],
        [data-testid="stSidebar"] div[data-testid="stMetricLabel"] *,
        [data-testid="stSidebar"] div[data-testid="stMetric"] label,
        [data-testid="stSidebar"] div[data-testid="stMetric"] label * {
            color: #475467 !important;
            opacity: 1 !important;
        }
        [data-testid="stSidebar"] div[data-testid="stMetricValue"] {
            color: #162033 !important;
        }
        [data-testid="stSidebar"] div[data-testid="stMetricValue"] *,
        [data-testid="stSidebar"] div[data-testid="stMetricValue"] div {
            color: #162033 !important;
            opacity: 1 !important;
        }
        [data-testid="stSidebar"] input,
        [data-testid="stSidebar"] textarea,
        [data-testid="stSidebar"] [data-baseweb="select"] * {
            color: #162033;
        }
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2rem;
        }
        h1, h2, h3 {
            color: var(--era-ink);
            letter-spacing: 0;
        }
        div[data-testid="stMetric"] {
            background: var(--era-panel);
            border: 1px solid var(--era-border);
            border-radius: 8px;
            padding: 14px 16px;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.06);
        }
        div[data-testid="stMetricLabel"] p {
            color: var(--era-muted);
            font-size: 0.82rem;
        }
        div[data-testid="stMetricValue"] {
            color: var(--era-ink);
            font-size: 1.55rem;
        }
        .era-panel {
            background: var(--era-panel);
            border: 1px solid var(--era-border);
            border-radius: 8px;
            padding: 18px;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.06);
        }
        .era-page-title {
            display: flex;
            align-items: flex-start;
            justify-content: space-between;
            gap: 16px;
            margin-bottom: 14px;
        }
        .era-eyebrow {
            color: #1455d9;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 4px;
        }
        .era-subtitle {
            color: var(--era-muted);
            margin-top: -8px;
            max-width: 880px;
        }
        .risk-pill {
            display: inline-flex;
            align-items: center;
            border-radius: 999px;
            padding: 4px 10px;
            font-weight: 700;
            font-size: 0.82rem;
            color: white;
        }
        .priority {
            border-radius: 999px;
            padding: 3px 9px;
            color: white;
            font-size: 0.78rem;
            font-weight: 700;
        }
        .recommendation {
            background: #ffffff;
            border: 1px solid #d9e2ec;
            border-left: 5px solid #1455d9;
            border-radius: 8px;
            padding: 14px 16px;
            margin-bottom: 12px;
        }
        .recommendation h4 {
            margin: 0 0 6px 0;
            color: #162033;
        }
        .recommendation p {
            margin: 6px 0;
            color: #475467;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def sidebar_brand():
    st.sidebar.markdown(f"## {APP_NAME}")
    st.sidebar.caption("Enterprise HR risk intelligence")
    st.sidebar.divider()


def page_header(title: str, subtitle: str):
    st.markdown(
        f"""
        <div class="era-page-title">
            <div>
                <div class="era-eyebrow">Employee retention intelligence</div>
                <h1>{title}</h1>
                <p class="era-subtitle">{subtitle}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def risk_badge(level: str):
    color = RISK_COLORS.get(level, "#1455d9")
    st.markdown(
        f'<span class="risk-pill" style="background:{color};">{level} Risk</span>',
        unsafe_allow_html=True,
    )


def priority_badge(priority: str) -> str:
    colors = {"High": "#b42318", "Medium": "#b54708", "Low": "#027a48"}
    return f'<span class="priority" style="background:{colors.get(priority, "#1455d9")};">{priority}</span>'
