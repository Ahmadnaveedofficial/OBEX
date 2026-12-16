"""Colors, class information and global CSS."""

import streamlit as st

# Main color palette of the dashboard
P = {
    "bg": "#0E1822",
    "surface": "#162431",
    "surface2": "#1E3042",
    "border": "#2A3E52",
    "text": "#E8EFF5",
    "muted": "#9DB0C2",
    "faint": "#7F93A6",
    "accent": "#52B7C4",
    "accent2": "#7FD0DA",
    "sidebar": "#0A121A",
    "warn": "#E0B15E",
    "ok": "#62C195",
    "bad": "#E48383",
}

# One color for each tumor class
CLASS_COLORS = ["#52B7C4", "#E0B15E", "#8EA7F0", "#62C195"]

# Short description shown with each prediction
CLASS_DESCRIPTIONS = {
    "Glioma": "A dataset category representing glial-origin tumors.",
    "Meningioma": "A dataset category representing meningeal tumors.",
    "Pituitary Tumor": "A dataset category representing pituitary-region tumors.",
    "No Tumor": "Images labeled as having no tumor in this dataset.",
}


# Test-set recall per class, in CLASS_NAMES order
RECALL = [90.5, 65.3, 98.9, 93.1]


# All custom CSS lives here
def apply_styles():
    """Inject the dashboard CSS."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
        .stApp, .stApp p, .stApp label, .stApp button, h1, h2, h3, h4 {{ font-family: 'IBM Plex Sans', sans-serif !important; }}
        .stApp {{ background: {P["bg"]}; color: {P["text"]}; }}
        [data-testid="stHeader"] {{ background: transparent; }}
        [data-testid="stSidebar"] {{ background: {P["sidebar"]}; border-right: 1px solid {P["border"]}; }}
        .block-container {{ max-width: 1160px; padding-top: 3.5rem; }}
        [data-testid="stVerticalBlockBorderWrapper"] {{ border-color: {P["border"]}; }}
        .brand-name {{ font-size: 26px; font-weight: 700; letter-spacing: 4px; color: {P["accent2"]}; }}
        .brand-tag, .muted, .panel-subtitle, .metric-note, .class-description {{ color: {P["muted"]}; font-size: 13px; line-height: 1.6; }}
        [data-testid="stSidebar"] {{ border-right: 1px solid {P["border"]}; }}
        .brand {{ padding: 0 12px 26px; }}
        .brand-tag {{ margin-top: 6px; }}
        [data-testid="stSidebar"] .brand-name, [data-testid="stSidebar"] .brand-tag {{ color: {P["text"]}; }}
        [data-testid="stSidebar"] [role="radiogroup"] {{ gap: 8px; width: 100%; }}
        [data-testid="stSidebar"] [role="radiogroup"] label {{ width: 100%; margin: 0; padding: 11px 14px; border-radius: 10px; cursor: pointer; }}
        [data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {{ display: none; }}
        [data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: {P["surface"]}; }}
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{ background: {P["surface2"]}; }}
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {{ color: {P["accent2"]}; font-weight: 600; }}
        .page-head {{ margin-bottom: 22px; }}
        .page-title {{ font-size: 34px; font-weight: 700; line-height: 1.2; }}
        .page-subtitle {{ color: {P["muted"]}; font-size: 15px; line-height: 1.7; max-width: 680px; margin-top: 8px; }}
        .panel-title {{ font-size: 16px; font-weight: 600; }}
        .panel-subtitle {{ margin-bottom: 10px; }}
        .metric {{ background: {P["surface"]}; border: 1px solid {P["border"]}; border-radius: 10px; padding: 16px; min-height: 118px; margin-bottom: 18px; }}
        [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {{ gap: 1.5rem; }}
        .tile {{ background: {P["surface"]}; border: 1px solid {P["border"]}; border-radius: 10px; padding: 16px; min-height: 132px; }}
        .section-title {{ font-size: 20px; font-weight: 600; margin: 18px 0 2px; }}
        .metric-label {{ color: {P["muted"]}; font-size: 13px; }}
        .metric-value {{ font-size: 25px; font-weight: 600; margin: 5px 0 2px; }}
        .notice {{ background: {P["surface"]}; border: 1px solid {P["border"]}; border-radius: 10px; padding: 12px 15px; color: {P["muted"]}; font-size: 13px; margin: 14px 0; }}
        .class-dot {{ height: 9px; width: 9px; border-radius: 50%; display: inline-block; margin-right: 8px; }}
        [data-testid="stFileUploader"] section {{ background: {P["surface2"]}; border: 1px dashed {P["accent"]}; }}
        .empty {{ text-align: center; padding: 56px 15px; }}
        .empty-title {{ font-weight: 600; font-size: 16px; }}
        .empty-text {{ color: {P["muted"]}; font-size: 13px; }}
        .footer {{ border-top: 1px solid {P["border"]}; padding-top: 16px; margin-top: 36px; color: {P["faint"]}; font-size: 12px; }}
        </style>
        """,
        unsafe_allow_html=True,
    )