"""
Module de visualisations Plotly et Matplotlib pour le tableau de bord financier.

Palette homogène : bleu nuit (#0B1F3A), bleu institutionnel (#0284C7),
bleu clair (#38BDF8) et rouge alerte (#DC2626) sur fond blanc.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.styles import ALERT_RED, BLUE_ACCENT, BLUE_LIGHT, NAVY_DARK, NAVY_MID, SUCCESS_GREEN

MONTH_LABELS_FR = {
    "01": "Janv.",
    "02": "Fév.",
    "03": "Mars",
    "04": "Avr.",
    "05": "Mai",
    "06": "Juin",
    "07": "Juil.",
    "08": "Août",
    "09": "Sept.",
    "10": "Oct.",
    "11": "Nov.",
    "12": "Déc.",
}


def _format_month_fr(ym: str) -> str:
    """Convertit '2026-03' en 'Mars 2026'."""
    parts = str(ym).split("-")
    if len(parts) == 2 and parts[1] in MONTH_LABELS_FR:
        return f"{MONTH_LABELS_FR[parts[1]]} {parts[0]}"
    return str(ym)


def _apply_plotly_theme(fig: go.Figure, height: int = 380) -> go.Figure:
    """Applique un habillage professionnel blanc / bleu nuit à une figure Plotly."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=20, r=20, t=50, b=25),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#0F172A", size=12),
        title_font=dict(size=15, color=NAVY_DARK),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(255,255,255,0.8)",
        ),
    )
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#E2E8F0", zerolinecolor="#CBD5E1")
    return fig


def plot_expenses_by_category(df: pd.DataFrame) -> go.Figure:
    """Graphique Plotly des dépenses totales (DH) et volume par catégorie."""
    agg = (
        df.groupby("categorie", as_index=False)
        .agg(
            montant_total=("montant", "sum"),
            nb_notes=("id_note", "count"),
            nb_suspectes=("est_suspecte", "sum"),
        )
        .sort_values(by="montant_total", ascending=True)
    )

    fig = go.Figure(
        data=[
            go.Bar(
                y=agg["categorie"],
                x=agg["montant_total"],
                orientation="h",
                marker=dict(
                    color=agg["montant_total"],
                    colorscale=[[0.0, "#7DD3FC"], [0.5, BLUE_ACCENT], [1.0, NAVY_DARK]],
                ),
                text=[f"{v:,.0f} DH".replace(",", " ") for v in agg["montant_total"]],
                textposition="outside",
                customdata=np.stack([agg["nb_notes"], agg["nb_suspectes"]], axis=-1),
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Montant total : %{x:,.2f} DH<br>"
                    "Notes de frais : %{customdata[0]}<br>"
                    "Transactions suspectes : %{customdata[1]}<extra></extra>"
                ),
            )
        ]
    )
    fig.update_layout(
        title="Répartition des dépenses par catégorie (en DH)",
        xaxis_title="Montant total (DH)",
        yaxis_title="",
    )
    fig.update_xaxes(range=[0, float(agg["montant_total"].max()) * 1.22])
    return _apply_plotly_theme(fig, height=370)


def plot_monthly_evolution(df: pd.DataFrame) -> go.Figure:
    """Graphique Plotly d'évolution mensuelle des dépenses (DH) et des transactions suspectes."""
    monthly = (
        df.groupby("mois", as_index=False)
        .agg(
            montant_total=("montant", "sum"),
            nb_notes=("id_note", "count"),
            nb_suspectes=("est_suspecte", "sum"),
        )
        .sort_values("mois")
    )
    monthly["mois_fr"] = monthly["mois"].apply(_format_month_fr)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=monthly["mois_fr"],
            y=monthly["montant_total"],
            name="Dépenses totales (DH)",
            marker_color=BLUE_ACCENT,
            opacity=0.88,
            hovertemplate="<b>%{x}</b><br>Total : %{y:,.2f} DH<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=monthly["mois_fr"],
            y=monthly["nb_suspectes"],
            name="Transactions suspectes (nb)",
            yaxis="y2",
            mode="lines+markers",
            line=dict(color=ALERT_RED, width=3),
            marker=dict(size=8, color=ALERT_RED),
            hovertemplate="<b>%{x}</b><br>Suspectes : %{y}<extra></extra>",
        )
    )

    fig.update_layout(
        title="Évolution mensuelle des dépenses et des alertes",
        xaxis_title="Mois",
        yaxis=dict(title="Montant mensuel (DH)", gridcolor="#E2E8F0"),
        yaxis2=dict(
            title="Nb de transactions suspectes",
            overlaying="y",
            side="right",
            showgrid=False,
            rangemode="tozero",
        ),
    )
    return _apply_plotly_theme(fig, height=370)


def plot_rules_breakdown(rule_metrics_df: pd.DataFrame) -> go.Figure:
    """Graphique comparatif des alertes et de la précision/rappel par règle métier."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Précision (%)",
            x=rule_metrics_df["Règle"],
            y=rule_metrics_df["Précision"] * 100,
            marker_color=NAVY_DARK,
        )
    )
    fig.add_trace(
        go.Bar(
            name="Rappel (%)",
            x=rule_metrics_df["Règle"],
            y=rule_metrics_df["Rappel"] * 100,
            marker_color=BLUE_LIGHT,
        )
    )
    fig.update_layout(
        barmode="group",
        title="Précision et rappel par règle métier (%)",
        yaxis_title="Score (%)",
        yaxis=dict(range=[0, 108]),
    )
    return _apply_plotly_theme(fig, height=350)


def plot_mad_scores(df_mad: pd.DataFrame, z_threshold: float = 3.5) -> go.Figure:
    """Nuage de points des scores |zMAD| par catégorie avec ligne de seuil."""
    plot_df = df_mad.copy()
    plot_df["Statut"] = np.where(
        plot_df["alerte_mad"] == 1,
        f"Alerte MAD (|zMAD| > {z_threshold})",
        "Normal",
    )

    fig = px.strip(
        plot_df,
        x="categorie",
        y="abs_z_mad",
        color="Statut",
        color_discrete_map={
            f"Alerte MAD (|zMAD| > {z_threshold})": ALERT_RED,
            "Normal": BLUE_ACCENT,
        },
        hover_data={
            "id_note": True,
            "salarie_id": True,
            "montant": ":.2f",
            "z_mad": ":.2f",
            "abs_z_mad": False,
        },
        title=f"Distribution des scores robustes |zMAD| par catégorie (seuil = {z_threshold})",
    )
    fig.add_hline(
        y=z_threshold,
        line_dash="dash",
        line_color=ALERT_RED,
        annotation_text=f"Seuil |zMAD| = {z_threshold}",
        annotation_position="top right",
    )
    fig.update_layout(xaxis_title="Catégorie", yaxis_title="|zMAD|")
    return _apply_plotly_theme(fig, height=400)


def plot_isolation_forest_scatter(df_if: pd.DataFrame) -> go.Figure:
    """Nuage de points Isolation Forest : Montant (DH) vs Écart au profil salarié."""
    plot_df = df_if.copy()
    plot_df["Prédiction"] = np.where(
        plot_df["alerte_if"] == 1,
        "Anomalie (-1)",
        "Normal (1)",
    )

    fig = px.scatter(
        plot_df,
        x="ecart_profil",
        y="montant",
        color="Prédiction",
        symbol="justificatif",
        color_discrete_map={
            "Anomalie (-1)": ALERT_RED,
            "Normal (1)": BLUE_ACCENT,
        },
        hover_data={
            "id_note": True,
            "salarie_id": True,
            "categorie": True,
            "montant": ":.2f",
            "ecart_profil": ":.2f",
            "if_score_anomalie": ":.4f",
        },
        title="Espace de décision Isolation Forest : Montant vs Écart au profil salarié",
    )
    fig.update_layout(
        xaxis_title="Écart au profil (montant / montant_moyen_salarie)",
        yaxis_title="Montant de la note (DH)",
    )
    return _apply_plotly_theme(fig, height=410)


def plot_confusion_matrix_mpl(cm: np.ndarray, title: str = "Matrice de confusion") -> plt.Figure:
    """
    Génère une matrice de confusion claire avec Matplotlib
    dans la palette bleu nuit / bleu clair.
    """
    fig, ax = plt.subplots(figsize=(5.2, 4.0), dpi=130)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title(title, fontsize=12, fontweight="bold", color=NAVY_DARK, pad=12)

    classes = ["Normal (0)", "Fraude (1)"]
    tick_marks = np.arange(len(classes))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(["Prédit : Normal", "Prédit : Anomalie"], fontsize=9.5, color=NAVY_DARK)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(["Réel : Normal", "Réel : Fraude"], fontsize=9.5, color=NAVY_DARK)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    labels_desc = [["VN", "FP"], ["FN", "VP"]]
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "#FFFFFF" if cm[i, j] > thresh else NAVY_DARK
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n({labels_desc[i][j]})",
                ha="center",
                va="center",
                color=color,
                fontsize=11,
                fontweight="bold",
            )

    ax.set_ylabel("Vérité terrain", fontsize=10, color=NAVY_MID, fontweight="bold")
    ax.set_xlabel("Sortie du modèle", fontsize=10, color=NAVY_MID, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_methods_comparison(comparison_df: pd.DataFrame) -> go.Figure:
    """Graphique groupé comparant Précision, Rappel et Score F1 des trois méthodes."""
    fig = go.Figure()
    metrics = [
        ("Précision", NAVY_DARK),
        ("Rappel", BLUE_ACCENT),
        ("Score F1", SUCCESS_GREEN),
    ]
    for metric_col, color in metrics:
        fig.add_trace(
            go.Bar(
                name=metric_col,
                x=comparison_df["Méthode"],
                y=comparison_df[metric_col] * 100,
                marker_color=color,
                text=[f"{v * 100:.1f} %" for v in comparison_df[metric_col]],
                textposition="outside",
            )
        )

    fig.update_layout(
        barmode="group",
        title="Comparaison des performances des trois approches (%)",
        yaxis_title="Score (%)",
        yaxis=dict(range=[0, 115]),
    )
    return _apply_plotly_theme(fig, height=400)
