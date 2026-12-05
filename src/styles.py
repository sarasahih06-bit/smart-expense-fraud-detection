"""
Feuille de style CSS personnalisée et composants visuels réutilisables (cartes KPI, badges, en-têtes).

Palette financière institutionnelle :
- Bleu nuit profond (#0B1F3A / #0F2744)
- Bleu clair analytique (#0284C7 / #38BDF8 / #E0F2FE)
- Fond de page ardoise clair (#F4F7FB) et cartes blanches (#FFFFFF)
"""

from __future__ import annotations

import streamlit as st

NAVY_DARK = "#0B1F3A"
NAVY_MID = "#16335B"
BLUE_ACCENT = "#0284C7"
BLUE_LIGHT = "#38BDF8"
BLUE_SOFT = "#E0F2FE"
BG_PAGE = "#F4F7FB"
TEXT_PRIMARY = "#0F172A"
TEXT_MUTED = "#475569"
BORDER_SUBTLE = "#E2E8F0"
ALERT_RED = "#DC2626"
ALERT_AMBER = "#D97706"
SUCCESS_GREEN = "#059669"


def format_dh(amount: float) -> str:
    """Formate un montant en dirhams marocains (ex. 12 450,00 DH)."""
    formatted = f"{amount:,.2f}".replace(",", " ").replace(".", ",")
    return f"{formatted} DH"


def inject_custom_css() -> None:
    """Injecte le thème CSS financier bleu nuit / bleu clair dans Streamlit."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            color: {TEXT_PRIMARY};
        }}

        /* Fond global de l'espace principal */
        .stApp {{
            background-color: {BG_PAGE};
        }}

        /* Barre latérale bleu nuit */
        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, {NAVY_DARK} 0%, #0E294B 100%);
            border-right: 1px solid rgba(56, 189, 248, 0.18);
        }}

        [data-testid="stSidebar"] * {{
            color: #F1F5F9;
        }}

        [data-testid="stSidebar"] .stRadio > div {{
            gap: 0.35rem;
        }}

        [data-testid="stSidebar"] label[data-baseweb="radio"] {{
            background-color: rgba(255, 255, 255, 0.04);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 10px;
            padding: 0.55rem 0.75rem;
            transition: all 0.2s ease;
        }}

        [data-testid="stSidebar"] label[data-baseweb="radio"]:hover {{
            background-color: rgba(56, 189, 248, 0.14);
            border-color: rgba(56, 189, 248, 0.45);
        }}

        /* Bannière d'en-tête */
        .hero-banner {{
            background: linear-gradient(135deg, {NAVY_DARK} 0%, {NAVY_MID} 65%, #1E4976 100%);
            color: #FFFFFF;
            padding: 1.5rem 1.85rem;
            border-radius: 14px;
            margin-bottom: 1.25rem;
            box-shadow: 0 10px 25px -10px rgba(11, 31, 58, 0.35);
            border-left: 5px solid {BLUE_LIGHT};
        }}

        .hero-banner .hero-eyebrow {{
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: {BLUE_LIGHT};
            margin-bottom: 0.3rem;
        }}

        .hero-banner h1 {{
            color: #FFFFFF;
            font-size: 1.55rem;
            font-weight: 800;
            margin: 0 0 0.35rem 0;
            line-height: 1.25;
        }}

        .hero-banner p {{
            color: #CBD5E1;
            font-size: 0.92rem;
            margin: 0;
            line-height: 1.45;
        }}

        /* Cartes KPI blanches */
        .kpi-card {{
            background-color: #FFFFFF;
            border: 1px solid {BORDER_SUBTLE};
            border-top: 3px solid {BLUE_ACCENT};
            border-radius: 12px;
            padding: 1.05rem 1.15rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
            height: 100%;
        }}

        .kpi-card.navy {{
            border-top-color: {NAVY_DARK};
        }}

        .kpi-card.alert {{
            border-top-color: {ALERT_RED};
        }}

        .kpi-card.success {{
            border-top-color: {SUCCESS_GREEN};
        }}

        .kpi-label {{
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {TEXT_MUTED};
            margin-bottom: 0.35rem;
        }}

        .kpi-value {{
            font-size: 1.55rem;
            font-weight: 800;
            color: {NAVY_DARK};
            line-height: 1.15;
            margin-bottom: 0.3rem;
        }}

        .kpi-sub {{
            font-size: 0.8rem;
            color: {TEXT_MUTED};
        }}

        /* Conteneur de section blanc */
        .content-card {{
            background-color: #FFFFFF;
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 12px;
            padding: 1.2rem 1.35rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
            margin-bottom: 1rem;
        }}

        .section-title {{
            font-size: 1.05rem;
            font-weight: 700;
            color: {NAVY_DARK};
            margin-bottom: 0.6rem;
            display: flex;
            align-items: center;
            gap: 0.45rem;
        }}

        /* Bandeau de rappel déontologique / gouvernance */
        .governance-note {{
            background-color: #EFF6FF;
            border: 1px solid #BFDBFE;
            border-left: 4px solid {BLUE_ACCENT};
            border-radius: 10px;
            padding: 0.85rem 1.1rem;
            color: {NAVY_DARK};
            font-size: 0.88rem;
            margin-top: 0.75rem;
            margin-bottom: 0.75rem;
        }}

        /* Badges de statut */
        .badge-pill {{
            display: inline-block;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
        }}

        .badge-blue {{
            background-color: {BLUE_SOFT};
            color: #0369A1;
        }}

        .badge-red {{
            background-color: #FEE2E2;
            color: #B91C1C;
        }}

        /* Harmonisation des graphiques et tableaux Streamlit */
        [data-testid="stDataFrame"] {{
            background-color: #FFFFFF;
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 10px;
            padding: 0.25rem;
        }}

        div[data-testid="stMetric"] {{
            background-color: #FFFFFF;
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 12px;
            padding: 0.85rem 1rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(eyebrow: str, title: str, subtitle: str) -> None:
    """Affiche l'en-tête institutionnel d'une page."""
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-eyebrow">{eyebrow}</div>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str,
    variant: str = "default",
) -> None:
    """Affiche une carte KPI blanche stylisée."""
    cls = "kpi-card" if variant == "default" else f"kpi-card {variant}"
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_human_verification_notice() -> None:
    """Affiche le rappel obligatoire sur la vérification humaine des anomalies."""
    st.markdown(
        """
        <div class="governance-note">
            <strong>Rappel d'audit et de conformité :</strong> Une anomalie détectée par un algorithme
            ou une règle métier n'est pas une preuve de fraude. Toute transaction signalée doit
            impérativement faire l'objet d'une <strong>vérification humaine</strong> (contrôle des pièces,
            entretien avec le salarié et validation managériale) avant toute décision.
        </div>
        """,
        unsafe_allow_html=True,
    )
