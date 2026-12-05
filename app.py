"""
Point d'entrée principal de l'application Streamlit :
Smart Expense Fraud Detection – Détection intelligente de notes de frais suspectes.
"""

from __future__ import annotations

from pathlib import Path
import streamlit as st

from src.data_loader import DataValidationError, load_expense_data
from src.detectors import run_all_detections
from src.pages import (
    render_business_rules_page,
    render_comparison_page,
    render_dashboard_page,
    render_expense_reports_page,
    render_isolation_forest_page,
    render_mad_page,
)
from src.styles import inject_custom_css

DEFAULT_CSV_PATH = Path(__file__).resolve().parent / "notes_de_frais.csv"

PAGES = [
    "Tableau de bord",
    "Notes de frais",
    "Règles métier",
    "Détection statistique MAD",
    "Isolation Forest",
    "Comparaison",
]


def main() -> None:
    """Configure la page Streamlit, charge les données dynamiquement et affiche la navigation."""
    st.set_page_config(
        page_title="Smart Expense Fraud Detection",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_custom_css()

    # Barre latérale de navigation et gestion dynamique de la source CSV
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 0.4rem 0 0.8rem 0;">
                <div style="font-size:0.72rem; text-transform:uppercase; letter-spacing:0.09em; color:#38BDF8; font-weight:700;">
                    Audit & Conformité
                </div>
                <div style="font-size:1.18rem; font-weight:800; color:#FFFFFF; line-height:1.25; margin-top:0.2rem;">
                    Smart Expense Fraud Detection
                </div>
                <div style="font-size:0.78rem; color:#94A3B8; margin-top:0.25rem;">
                    Entreprise marocaine • 250 salariés • Devise DH
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected_page = st.radio(
            "Navigation",
            options=PAGES,
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown("**Source de données CSV**")
        uploaded_file = st.file_uploader(
            "Charger un autre fichier CSV (optionnel)",
            type=["csv"],
            help="Par défaut, l'application lit dynamiquement `notes_de_frais.csv`.",
        )

        if st.button("Actualiser les données", use_container_width=True):
            st.rerun()

    # Chargement dynamique du CSV (fichier téléversé ou fichier local par défaut)
    source = uploaded_file if uploaded_file is not None else DEFAULT_CSV_PATH
    try:
        load_res = load_expense_data(source)
    except DataValidationError as exc:
        st.error(f"Erreur de chargement des données : {exc}")
        st.info(
            "Vérifiez que le fichier `notes_de_frais.csv` est présent à la racine du projet "
            "et contient les colonnes requises : `id_note`, `salarie_id`, `date`, `categorie`, "
            "`montant`, `justificatif`, `montant_moyen_salarie`, `fraude`."
        )
        st.stop()

    with st.sidebar:
        source_label = uploaded_file.name if uploaded_file is not None else DEFAULT_CSV_PATH.name
        st.caption(f"Fichier actif : `{source_label}`")
        st.caption(f"Lignes valides : {len(load_res.df)} / {load_res.total_raw_rows}")
        if load_res.dropped_rows > 0:
            st.warning(f"{load_res.dropped_rows} ligne(s) invalide(s) ignorée(s).")
        st.markdown(
            """
            <div style="font-size:0.74rem; color:#CBD5E1; margin-top:0.8rem; line-height:1.4;">
                Données fictives à usage pédagogique.<br>
                Toute alerte nécessite une vérification humaine.
            </div>
            """,
            unsafe_allow_html=True,
        )

    for warn in load_res.warnings:
        st.warning(warn)

    # Calcul dynamique de toutes les méthodes sur les données chargées
    results = run_all_detections(
        load_res.df,
        rules_threshold=1,
        mad_threshold=3.5,
        if_contamination=0.1,
        if_random_state=42,
    )

    if selected_page == "Tableau de bord":
        render_dashboard_page(results)
    elif selected_page == "Notes de frais":
        render_expense_reports_page(results)
    elif selected_page == "Règles métier":
        render_business_rules_page(results)
    elif selected_page == "Détection statistique MAD":
        render_mad_page(results)
    elif selected_page == "Isolation Forest":
        render_isolation_forest_page(results)
    elif selected_page == "Comparaison":
        render_comparison_page(results)


if __name__ == "__main__":
    main()
