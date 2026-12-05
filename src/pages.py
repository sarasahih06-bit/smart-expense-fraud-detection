"""
Rendu des 6 pages de l'application Streamlit :
1. Tableau de bord
2. Notes de frais
3. Règles métier
4. Détection statistique MAD
5. Isolation Forest
6. Comparaison
"""

from __future__ import annotations

from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.charts import (
    plot_confusion_matrix_mpl,
    plot_expenses_by_category,
    plot_isolation_forest_scatter,
    plot_mad_scores,
    plot_methods_comparison,
    plot_monthly_evolution,
    plot_rules_breakdown,
)
from src.detectors import ISOF_FEATURES, run_business_rules
from src.styles import (
    format_dh,
    render_human_verification_notice,
    render_kpi_card,
    render_page_header,
)


def _pct(val: float) -> str:
    return f"{val * 100:.1f} %"


def render_dashboard_page(results: Dict[str, object]) -> None:
    """Page 1 – Tableau de bord général et suivi des dépenses."""
    df: pd.DataFrame = results["df"]  # type: ignore[assignment]
    rules_res = results["rules"]
    mad_res = results["mad"]
    if_res = results["isolation_forest"]

    render_page_header(
        eyebrow="Direction Financière & Audit Interne • Maroc (250 salariés)",
        title="Tableau de bord – Détection de notes de frais suspectes",
        subtitle=(
            "Vue consolidée des dépenses professionnelles en dirhams (DH) et synthèse "
            "des alertes générées par les trois approches de détection."
        ),
    )

    total_amount = float(df["montant"].sum())
    total_notes = len(df)
    nb_suspects = int(df["est_suspecte"].sum())
    suspect_amount = float(df.loc[df["est_suspecte"] == 1, "montant"].sum())
    nb_frauds_gt = int(df["fraude"].sum())
    fraud_rate = (nb_frauds_gt / total_notes) if total_notes > 0 else 0.0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Montant total des dépenses",
            format_dh(total_amount),
            f"Moyenne : {format_dh(total_amount / total_notes)} / note",
            variant="navy",
        )
    with c2:
        render_kpi_card(
            "Total des notes de frais",
            f"{total_notes}",
            f"{df['salarie_id'].nunique()} salariés concernés",
            variant="default",
        )
    with c3:
        render_kpi_card(
            "Transactions suspectes",
            f"{nb_suspects}",
            f"Soit {_pct(nb_suspects / total_notes)} des notes (≥ 1 méthode)",
            variant="alert",
        )
    with c4:
        render_kpi_card(
            "Montant sous vigilance",
            format_dh(suspect_amount),
            f"Référence audit (vérité terrain) : {nb_frauds_gt} fraudes ({_pct(fraud_rate)})",
            variant="success",
        )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    # Statistiques de détection par approche
    st.markdown('<div class="section-title">Statistiques de détection par approche</div>', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric(
            "Alertes – Règles métier",
            f"{rules_res.combined_metrics.alerts}",  # type: ignore[attr-defined]
            f"Précision {_pct(rules_res.combined_metrics.precision)}",  # type: ignore[attr-defined]
        )
    with m2:
        st.metric(
            "Alertes – Score MAD",
            f"{mad_res.metrics.alerts}",  # type: ignore[attr-defined]
            f"Précision {_pct(mad_res.metrics.precision)}",  # type: ignore[attr-defined]
        )
    with m3:
        st.metric(
            "Alertes – Isolation Forest",
            f"{if_res.metrics.alerts}",  # type: ignore[attr-defined]
            f"Précision {_pct(if_res.metrics.precision)}",  # type: ignore[attr-defined]
        )
    with m4:
        consensus_2plus = int((df["nb_methodes_alerte"] >= 2).sum())
        st.metric(
            "Alertes convergentes (≥ 2 méthodes)",
            f"{consensus_2plus}",
            "Priorité d'audit élevée",
        )

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

    # Graphiques principaux
    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(plot_expenses_by_category(df), use_container_width=True)
    with col_right:
        st.plotly_chart(plot_monthly_evolution(df), use_container_width=True)

    # Synthèse tabulaire par catégorie
    st.markdown('<div class="section-title">Synthèse financière par catégorie</div>', unsafe_allow_html=True)
    cat_summary = (
        df.groupby("categorie", as_index=False)
        .agg(
            nb_notes=("id_note", "count"),
            montant_total=("montant", "sum"),
            montant_moyen=("montant", "mean"),
            sans_justif=("sans_justif", "sum"),
            nb_suspectes=("est_suspecte", "sum"),
        )
        .sort_values("montant_total", ascending=False)
    )
    cat_summary["Montant total (DH)"] = cat_summary["montant_total"].apply(format_dh)
    cat_summary["Montant moyen (DH)"] = cat_summary["montant_moyen"].apply(format_dh)
    cat_display = cat_summary[
        ["categorie", "nb_notes", "Montant total (DH)", "Montant moyen (DH)", "sans_justif", "nb_suspectes"]
    ].rename(
        columns={
            "categorie": "Catégorie",
            "nb_notes": "Notes",
            "sans_justif": "Sans justificatif",
            "nb_suspectes": "Transactions suspectes",
        }
    )
    st.dataframe(cat_display, use_container_width=True, hide_index=True)

    render_human_verification_notice()


def render_expense_reports_page(results: Dict[str, object]) -> None:
    """Page 2 – Explorateur interactif des notes de frais."""
    df: pd.DataFrame = results["df"]  # type: ignore[assignment]

    render_page_header(
        eyebrow="Exploration & Contrôle des Pièces",
        title="Registre interactif des notes de frais",
        subtitle=(
            "Recherchez, filtrez et inspectez l'ensemble des notes de frais. "
            "Les transactions signalées par les moteurs de détection sont mises en évidence."
        ),
    )

    with st.container():
        f1, f2, f3 = st.columns([1.3, 1.2, 1.2])
        with f1:
            search_query = st.text_input(
                "Recherche (ID note ou ID salarié)",
                placeholder="Ex. NF-2026-013 ou SAL-197",
            ).strip().lower()
        with f2:
            employees = ["Tous les salariés"] + sorted(df["salarie_id"].unique().tolist())
            selected_emp = st.selectbox("Salarié", employees)
        with f3:
            categories = sorted(df["categorie"].unique().tolist())
            selected_cats = st.multiselect("Catégories", categories, default=categories)

        f4, f5, f6, f7 = st.columns([1.2, 1.4, 0.9, 0.9])
        min_date = df["date"].min().date()
        max_date = df["date"].max().date()
        with f4:
            date_range = st.date_input(
                "Période",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date,
            )
        with f5:
            min_amt = float(np.floor(df["montant"].min()))
            max_amt = float(np.ceil(df["montant"].max()))
            if min_amt >= max_amt:
                max_amt = min_amt + 1.0
            amt_range = st.slider(
                "Montant (DH)",
                min_value=min_amt,
                max_value=max_amt,
                value=(min_amt, max_amt),
            )
        with f6:
            justif_filter = st.selectbox("Justificatif", ["Tous", "Oui", "Non"])
        with f7:
            suspect_filter = st.selectbox(
                "Statut alerte",
                ["Toutes", "Suspectes uniquement", "Normales uniquement"],
            )

    filtered = df.copy()
    if search_query:
        mask_search = (
            filtered["id_note"].str.lower().str.contains(search_query, na=False)
            | filtered["salarie_id"].str.lower().str.contains(search_query, na=False)
        )
        filtered = filtered[mask_search]

    if selected_emp != "Tous les salariés":
        filtered = filtered[filtered["salarie_id"] == selected_emp]

    if selected_cats:
        filtered = filtered[filtered["categorie"].isin(selected_cats)]
    else:
        filtered = filtered.iloc[0:0]

    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start_d, end_d = date_range
        filtered = filtered[
            (filtered["date"].dt.date >= start_d) & (filtered["date"].dt.date <= end_d)
        ]

    filtered = filtered[
        (filtered["montant"] >= amt_range[0]) & (filtered["montant"] <= amt_range[1])
    ]

    if justif_filter != "Tous":
        filtered = filtered[filtered["justificatif"] == justif_filter]

    if suspect_filter == "Suspectes uniquement":
        filtered = filtered[filtered["est_suspecte"] == 1]
    elif suspect_filter == "Normales uniquement":
        filtered = filtered[filtered["est_suspecte"] == 0]

    # Indicateurs sur la sélection filtrée
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Notes affichées", f"{len(filtered)} / {len(df)}")
    k2.metric("Montant filtré", format_dh(float(filtered["montant"].sum())) if not filtered.empty else "0,00 DH")
    k3.metric("Sans justificatif", f"{int(filtered['sans_justif'].sum())}")
    k4.metric("Transactions suspectes", f"{int(filtered['est_suspecte'].sum())}")

    if filtered.empty:
        st.info("Aucune note de frais ne correspond aux critères de filtrage sélectionnés.")
        return

    display_df = pd.DataFrame(
        {
            "ID Note": filtered["id_note"],
            "Salarié": filtered["salarie_id"],
            "Date": filtered["date"].dt.strftime("%Y-%m-%d"),
            "Catégorie": filtered["categorie"],
            "Montant (DH)": filtered["montant"].round(2),
            "Moy. Salarié (DH)": filtered["montant_moyen_salarie"].round(2),
            "Écart profil": filtered["ecart_profil"].round(2),
            "Justificatif": np.where(filtered["a_justificatif"] == 1, "✅ Oui", "❌ Non"),
            "Règles": filtered["score_regles"],
            "|zMAD|": filtered["abs_z_mad"].round(2),
            "Isolation Forest": np.where(filtered["alerte_if"] == 1, "⚠️ Anomalie", "Normal"),
            "Statut": np.where(
                filtered["est_suspecte"] == 1,
                "🚨 Suspecte (" + filtered["nb_methodes_alerte"].astype(str) + "/3)",
                "Normal",
            ),
            "_suspect_flag": filtered["est_suspecte"],
        }
    )

    def _highlight_suspect_row(row: pd.Series) -> list[str]:
        if row["_suspect_flag"] == 1:
            return ["background-color: #FEF2F2; color: #7F1D1D; font-weight: 500;"] * len(row)
        return [""] * len(row)

    styled = (
        display_df.style.apply(_highlight_suspect_row, axis=1)
        .format({"Montant (DH)": "{:.2f}", "Moy. Salarié (DH)": "{:.2f}", "Écart profil": "{:.2f}×", "|zMAD|": "{:.2f}"})
    )

    st.dataframe(
        styled,
        use_container_width=True,
        hide_index=True,
        column_config={"_suspect_flag": None},
        height=480,
    )

    csv_export = filtered[
        [
            "id_note",
            "salarie_id",
            "date",
            "categorie",
            "montant",
            "justificatif",
            "montant_moyen_salarie",
            "score_regles",
            "z_mad",
            "alerte_if",
            "nb_methodes_alerte",
        ]
    ].to_csv(index=False).encode("utf-8-sig")

    st.download_button(
        label="Télécharger la sélection filtrée (CSV)",
        data=csv_export,
        file_name="notes_de_frais_filtrees.csv",
        mime="text/csv",
    )


def render_business_rules_page(results: Dict[str, object]) -> None:
    """Page 3 – Détection par règles métier (R1, R2, R3 + score combiné)."""
    base_df: pd.DataFrame = results["df"]  # type: ignore[assignment]

    render_page_header(
        eyebrow="Approche 1 • Contrôle Déterministe",
        title="Détection par règles métier (R1, R2, R3)",
        subtitle=(
            "Application de règles d'audit explicites issues de la politique de remboursement "
            "et construction d'un score combiné de suspicion."
        ),
    )

    st.markdown(
        """
        <div class="content-card">
            <div class="section-title">Définition des trois règles métier</div>
            <ul>
                <li><strong>R1 – Justificatif manquant :</strong> la note de frais est déclarée sans pièce justificative (<code>justificatif = Non</code>).</li>
                <li><strong>R2 – Dépassement du profil salarié :</strong> le montant est strictement supérieur à 3 fois le montant moyen habituel du salarié (<code>montant &gt; 3 × montant_moyen_salarie</code>).</li>
                <li><strong>R3 – Dépense le week-end :</strong> la transaction a été enregistrée un samedi ou un dimanche.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    threshold = st.radio(
        "Seuil du score combiné pour déclencher une alerte globale (nombre de règles déclenchées) :",
        options=[1, 2, 3],
        index=0,
        horizontal=True,
        format_func=lambda x: f"Score ≥ {x} règle(s)",
    )

    rules_res = run_business_rules(base_df, combined_threshold=threshold)
    df_r = rules_res.df

    # Tableau de performance par règle
    rule_rows = []
    for m in rules_res.rule_metrics:
        rule_rows.append(
            {
                "Règle": m.method_name,
                "Alertes": m.alerts,
                "Fraudes détectées": m.detected_frauds,
                "Précision": m.precision,
                "Rappel": m.recall,
                "Score F1": m.f1_score,
            }
        )
    rule_df = pd.DataFrame(rule_rows)

    col_tbl, col_viz = st.columns([1.15, 1.0])
    with col_tbl:
        st.markdown('<div class="section-title">Performance individuelle de chaque règle</div>', unsafe_allow_html=True)
        st.dataframe(
            rule_df.style.format(
                {"Précision": "{:.1%}", "Rappel": "{:.1%}", "Score F1": "{:.1%}"}
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown('<div class="section-title" style="margin-top:0.8rem;">Distribution du score combiné (0 à 3)</div>', unsafe_allow_html=True)
        score_dist = (
            df_r.groupby("score_regles", as_index=False)
            .agg(
                nb_notes=("id_note", "count"),
                fraudes_reelles=("fraude", "sum"),
                montant_total=("montant", "sum"),
            )
            .sort_values("score_regles")
        )
        score_dist["Montant total (DH)"] = score_dist["montant_total"].apply(format_dh)
        st.dataframe(
            score_dist[["score_regles", "nb_notes", "fraudes_reelles", "Montant total (DH)"]].rename(
                columns={
                    "score_regles": "Score (règles déclenchées)",
                    "nb_notes": "Nombre de notes",
                    "fraudes_reelles": "Fraudes réelles (vérité terrain)",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    with col_viz:
        st.plotly_chart(plot_rules_breakdown(rule_df), use_container_width=True)

    # KPIs du score combiné
    cm_metrics = rules_res.combined_metrics
    st.markdown(f'<div class="section-title">Performance du score combiné (score ≥ {threshold})</div>', unsafe_allow_html=True)
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Alertes émises", f"{cm_metrics.alerts}")
    k2.metric("Fraudes détectées", f"{cm_metrics.detected_frauds} / {cm_metrics.total_frauds}")
    k3.metric("Précision", _pct(cm_metrics.precision))
    k4.metric("Rappel", _pct(cm_metrics.recall))
    k5.metric("Score F1", _pct(cm_metrics.f1_score))

    flagged = df_r[df_r["alerte_regles"] == 1].sort_values(
        by=["score_regles", "montant"], ascending=[False, False]
    )
    st.markdown(f'<div class="section-title" style="margin-top:0.8rem;">Transactions déclenchant le score combiné ({len(flagged)})</div>', unsafe_allow_html=True)
    if flagged.empty:
        st.info("Aucune transaction n'atteint ce seuil de score combiné.")
    else:
        st.dataframe(
            flagged[
                [
                    "id_note",
                    "salarie_id",
                    "date",
                    "categorie",
                    "montant",
                    "montant_moyen_salarie",
                    "justificatif",
                    "r1_sans_justif",
                    "r2_montant_3x",
                    "r3_weekend",
                    "score_regles",
                ]
            ].rename(
                columns={
                    "id_note": "ID Note",
                    "salarie_id": "Salarié",
                    "date": "Date",
                    "categorie": "Catégorie",
                    "montant": "Montant (DH)",
                    "montant_moyen_salarie": "Moy. Salarié (DH)",
                    "justificatif": "Justificatif",
                    "r1_sans_justif": "R1",
                    "r2_montant_3x": "R2",
                    "r3_weekend": "R3",
                    "score_regles": "Score combiné",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    render_human_verification_notice()


def render_mad_page(results: Dict[str, object]) -> None:
    """Page 4 – Détection statistique robuste par score MAD."""
    mad_res = results["mad"]
    df_mad = mad_res.df  # type: ignore[attr-defined]
    cat_stats = mad_res.category_stats  # type: ignore[attr-defined]
    metrics = mad_res.metrics  # type: ignore[attr-defined]

    render_page_header(
        eyebrow="Approche 2 • Statistique Robuste",
        title="Détection statistique par score MAD",
        subtitle=(
            "Identification des montants atypiques au sein de chaque catégorie via la médiane "
            "et l'écart absolu médian (Median Absolute Deviation)."
        ),
    )

    st.markdown(
        """
        <div class="content-card">
            <div class="section-title">Formule mathématique et gestion des cas limites</div>
            <p style="margin-bottom:0.4rem;">
                Pour chaque catégorie de dépense, on calcule la médiane puis la dispersion robuste
                <code>MAD = médiane(|x - médiane|)</code>, avant de dériver le Z-score robuste :
            </p>
            <p style="font-size:1.02rem; font-weight:600; color:#0B1F3A; margin:0.4rem 0;">
                zMAD = 0,6745 × (x - médiane) / MAD
            </p>
            <p style="margin-bottom:0;">
                Une transaction est signalée lorsque <strong>|zMAD| &gt; 3,5</strong>.
                Si une catégorie présente une <code>MAD = 0</code> (plus de 50 % de montants identiques),
                la division est neutralisée en toute sécurité (<code>zMAD = 0,0</code>) afin d'éviter toute erreur numérique.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if mad_res.zero_mad_categories:  # type: ignore[attr-defined]
        st.warning(
            "Attention : MAD égale à 0 détectée pour la/les catégorie(s) suivante(s) : "
            + ", ".join(mad_res.zero_mad_categories)  # type: ignore[attr-defined]
            + ". Le score zMAD a été fixé à 0,0 pour ces catégories."
        )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Alertes MAD (|zMAD| > 3,5)", f"{metrics.alerts}")
    k2.metric("Fraudes détectées", f"{metrics.detected_frauds} / {metrics.total_frauds}")
    k3.metric("Précision", _pct(metrics.precision))
    k4.metric("Rappel", _pct(metrics.recall))
    k5.metric("Score F1", _pct(metrics.f1_score))

    col_tbl, col_viz = st.columns([1.0, 1.25])
    with col_tbl:
        st.markdown('<div class="section-title">Paramètres robustes par catégorie</div>', unsafe_allow_html=True)
        cat_disp = cat_stats.copy()
        cat_disp["Médiane (DH)"] = cat_disp["mediane"].apply(format_dh)
        cat_disp["MAD (DH)"] = cat_disp["mad"].apply(format_dh)
        cat_disp["Montant max (DH)"] = cat_disp["montant_max"].apply(format_dh)
        cat_disp["MAD = 0"] = np.where(cat_disp["mad_nul"], "Oui", "Non")
        st.dataframe(
            cat_disp[
                ["categorie", "effectif", "Médiane (DH)", "MAD (DH)", "Montant max (DH)", "MAD = 0", "nb_alertes"]
            ].rename(
                columns={
                    "categorie": "Catégorie",
                    "effectif": "Effectif",
                    "nb_alertes": "Alertes",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    with col_viz:
        st.plotly_chart(plot_mad_scores(df_mad, z_threshold=mad_res.threshold), use_container_width=True)  # type: ignore[attr-defined]

    flagged = df_mad[df_mad["alerte_mad"] == 1].sort_values("abs_z_mad", ascending=False)
    st.markdown(f'<div class="section-title">Transactions signalées par le score MAD ({len(flagged)})</div>', unsafe_allow_html=True)
    if flagged.empty:
        st.info("Aucune transaction ne dépasse le seuil |zMAD| > 3,5.")
    else:
        st.dataframe(
            flagged[
                [
                    "id_note",
                    "salarie_id",
                    "date",
                    "categorie",
                    "montant",
                    "mediane_categorie",
                    "mad_categorie",
                    "z_mad",
                    "justificatif",
                ]
            ].rename(
                columns={
                    "id_note": "ID Note",
                    "salarie_id": "Salarié",
                    "date": "Date",
                    "categorie": "Catégorie",
                    "montant": "Montant (DH)",
                    "mediane_categorie": "Médiane cat. (DH)",
                    "mad_categorie": "MAD cat. (DH)",
                    "z_mad": "Score zMAD",
                    "justificatif": "Justificatif",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    render_human_verification_notice()


def render_isolation_forest_page(results: Dict[str, object]) -> None:
    """Page 5 – Détection non supervisée par Isolation Forest."""
    if_res = results["isolation_forest"]
    df_if = if_res.df  # type: ignore[attr-defined]
    metrics = if_res.metrics  # type: ignore[attr-defined]

    render_page_header(
        eyebrow="Approche 3 • Machine Learning Non Supervisé",
        title="Détection d'anomalies par Isolation Forest",
        subtitle=(
            "Modèle multivarié Scikit-learn entraîné sans étiquette de fraude "
            "(contamination = 0,1 ; random_state = 42)."
        ),
    )

    st.markdown(
        f"""
        <div class="content-card">
            <div class="section-title">Configuration du modèle et variables explicatives</div>
            <p style="margin-bottom:0.45rem;">
                Variables utilisées en entrée de <code>fit_predict()</code> :
                <code>{", ".join(ISOF_FEATURES)}</code>
                (où <code>ecart_profil = montant / montant_moyen_salarie</code>).
            </p>
            <p style="margin-bottom:0;">
                <strong>Garantie méthodologique :</strong> la colonne <code>fraude</code> est strictement
                exclue des variables explicatives. Les sorties du modèle sont interprétées ainsi :
                <code>-1</code> = anomalie suspecte, <code>1</code> = observation normale.
                L'évaluation ci-dessous compare ces prédictions à la vérité terrain a posteriori.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Anomalies (-1)", f"{metrics.alerts}")
    k2.metric("Fraudes détectées (VP)", f"{metrics.detected_frauds} / {metrics.total_frauds}")
    k3.metric("Précision", _pct(metrics.precision))
    k4.metric("Rappel", _pct(metrics.recall))
    k5.metric("Score F1", _pct(metrics.f1_score))

    col_cm, col_scatter = st.columns([0.9, 1.35])
    with col_cm:
        st.markdown('<div class="section-title">Matrice de confusion (vérité terrain)</div>', unsafe_allow_html=True)
        fig_cm = plot_confusion_matrix_mpl(metrics.cm, title="Matrice de confusion – Isolation Forest")
        st.pyplot(fig_cm, use_container_width=True)
        plt.close(fig_cm)
        st.caption(
            f"Vrais Positifs (VP) : {metrics.tp} | Faux Positifs (FP) : {metrics.fp} | "
            f"Faux Négatifs (FN) : {metrics.fn} | Vrais Négatifs (VN) : {metrics.tn}"
        )

    with col_scatter:
        st.plotly_chart(plot_isolation_forest_scatter(df_if), use_container_width=True)

    anomalies = df_if[df_if["alerte_if"] == 1].sort_values("if_score_anomalie", ascending=False)
    st.markdown(f'<div class="section-title">Anomalies isolées par le modèle ({len(anomalies)})</div>', unsafe_allow_html=True)
    st.dataframe(
        anomalies[
            [
                "id_note",
                "salarie_id",
                "date",
                "categorie",
                "montant",
                "ecart_profil",
                "est_weekend",
                "sans_justif",
                "if_prediction_brute",
                "if_score_anomalie",
            ]
        ].rename(
            columns={
                "id_note": "ID Note",
                "salarie_id": "Salarié",
                "date": "Date",
                "categorie": "Catégorie",
                "montant": "Montant (DH)",
                "ecart_profil": "Écart profil",
                "est_weekend": "Week-end (0/1)",
                "sans_justif": "Sans justif. (0/1)",
                "if_prediction_brute": "Sortie fit_predict",
                "if_score_anomalie": "Score d'anomalie",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    render_human_verification_notice()


def render_comparison_page(results: Dict[str, object]) -> None:
    """Page 6 – Comparaison synthétique des trois approches."""
    comparison_df: pd.DataFrame = results["comparison_df"]  # type: ignore[assignment]
    df: pd.DataFrame = results["df"]  # type: ignore[assignment]

    render_page_header(
        eyebrow="Benchmark & Synthèse Décisionnelle",
        title="Comparaison des trois approches de détection",
        subtitle=(
            "Évaluation comparative de la précision, du rappel, du score F1 et du volume d'alertes "
            "pour orienter la stratégie de contrôle interne."
        ),
    )

    # Tableau comparatif exigé
    st.markdown('<div class="section-title">Tableau comparatif des performances</div>', unsafe_allow_html=True)
    comp_display = comparison_df[
        ["Méthode", "Précision", "Rappel", "Score F1", "Nombre d'alertes", "Fraudes détectées (VP)"]
    ].copy()
    st.dataframe(
        comp_display.style.format(
            {"Précision": "{:.1%}", "Rappel": "{:.1%}", "Score F1": "{:.1%}"}
        ),
        use_container_width=True,
        hide_index=True,
    )

    col_chart, col_overlap = st.columns([1.3, 1.0])
    with col_chart:
        st.plotly_chart(plot_methods_comparison(comparison_df), use_container_width=True)

    with col_overlap:
        st.markdown('<div class="section-title">Convergence entre les méthodes</div>', unsafe_allow_html=True)
        overlap = (
            df.groupby("nb_methodes_alerte", as_index=False)
            .agg(
                nb_notes=("id_note", "count"),
                fraudes_reelles=("fraude", "sum"),
                montant_total=("montant", "sum"),
            )
            .sort_values("nb_methodes_alerte", ascending=False)
        )
        overlap["Montant total (DH)"] = overlap["montant_total"].apply(format_dh)
        st.dataframe(
            overlap[["nb_methodes_alerte", "nb_notes", "fraudes_reelles", "Montant total (DH)"]].rename(
                columns={
                    "nb_methodes_alerte": "Nb méthodes en alerte",
                    "nb_notes": "Notes",
                    "fraudes_reelles": "Fraudes réelles",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        best_row = comparison_df.sort_values("Score F1", ascending=False).iloc[0]
        st.info(
            f"Meilleur compromis Précision / Rappel (Score F1) sur ce jeu de données : "
            f"**{best_row['Méthode']}** avec un F1 de **{best_row['Score F1'] * 100:.1f} %**."
        )

    # Analyse qualitative : Forces et Limites
    st.markdown('<div class="section-title">Analyse qualitative : Forces et limites de chaque méthode</div>', unsafe_allow_html=True)
    a1, a2, a3 = st.columns(3)
    with a1:
        st.markdown(
            """
            <div class="content-card">
                <div class="section-title">1. Règles métier</div>
                <p><strong>Points forts :</strong></p>
                <ul>
                    <li>Transparence et explicabilité immédiate auprès des auditeurs et salariés.</li>
                    <li>Alignement direct avec la politique interne de notes de frais.</li>
                    <li>Aucune phase d'entraînement requise.</li>
                </ul>
                <p><strong>Limites :</strong></p>
                <ul>
                    <li>Génère des faux positifs si le seuil est trop bas (ex. petit achat sans ticket ou mission légitime le week-end).</li>
                    <li>Peut être contournée par des fraudeurs connaissant les seuils fixes (ex. 2,9× la moyenne).</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with a2:
        st.markdown(
            """
            <div class="content-card">
                <div class="section-title">2. Score statistique MAD</div>
                <p><strong>Points forts :</strong></p>
                <ul>
                    <li>Très robuste aux valeurs extrêmes grâce à l'utilisation de la médiane plutôt que de la moyenne.</li>
                    <li>Adapté aux spécificités de chaque catégorie (un hôtel diffère d'un taxi).</li>
                    <li>Haute précision sur les montants anormalement élevés.</li>
                </ul>
                <p><strong>Limites :</strong></p>
                <ul>
                    <li>Analyse uniquement univariée sur le montant : ignore l'absence de justificatif ou le week-end.</li>
                    <li>Inopérant si la dispersion médiane (MAD) d'une catégorie vaut 0.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with a3:
        st.markdown(
            """
            <div class="content-card">
                <div class="section-title">3. Isolation Forest (ML)</div>
                <p><strong>Points forts :</strong></p>
                <ul>
                    <li>Détection multivariée combinant montant, profil salarié, week-end et justificatif.</li>
                    <li>Capte des fraudes complexes ou combinées sans nécessiter d'étiquettes de fraude.</li>
                    <li>Fournit un score continu permettant de prioriser les audits.</li>
                </ul>
                <p><strong>Limites :</strong></p>
                <ul>
                    <li>Sensible au paramètre <code>contamination</code> (fixe à 10 % ici, donc ~20 alertes par construction).</li>
                    <li>Moins immédiatement interprétable qu'une règle métier simple.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_human_verification_notice()
