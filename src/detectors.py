"""
Moteurs de détection des transactions suspectes :
1. Règles métier (R1, R2, R3 + score combiné)
2. Score statistique robuste MAD (Median Absolute Deviation)
3. Machine Learning non supervisé (Isolation Forest)

IMPORTANT : La colonne `fraude` ne doit JAMAIS être utilisée comme variable
d'entrée ou d'entraînement dans aucune des trois méthodes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.metrics import DetectionMetrics, compute_binary_metrics

# Constante de cohérence asymptotique vers l'écart-type d'une loi normale
MAD_NORMAL_CONSTANT = 0.6745

# Variables explicatives autorisées pour Isolation Forest (sans `fraude`)
ISOF_FEATURES: List[str] = [
    "montant",
    "ecart_profil",
    "est_weekend",
    "sans_justif",
]


@dataclass
class BusinessRulesResult:
    """Résultats complets de la détection par règles métier."""

    df: pd.DataFrame
    rule_metrics: List[DetectionMetrics]
    combined_metrics: DetectionMetrics
    threshold: int


@dataclass
class MadResult:
    """Résultats complets de la détection statistique par score MAD."""

    df: pd.DataFrame
    category_stats: pd.DataFrame
    metrics: DetectionMetrics
    threshold: float
    zero_mad_categories: List[str]


@dataclass
class IsolationForestResult:
    """Résultats complets de la détection par Isolation Forest."""

    df: pd.DataFrame
    metrics: DetectionMetrics
    features_used: List[str]
    contamination: float
    random_state: int


def run_business_rules(
    df: pd.DataFrame,
    combined_threshold: int = 1,
) -> BusinessRulesResult:
    """
    Applique les trois règles métier :
    - R1 : Justificatif manquant (`sans_justif == 1`)
    - R2 : Montant > 3 × montant moyen du salarié
    - R3 : Dépense effectuée le week-end (samedi ou dimanche)

    Calcule ensuite le score de suspicion combiné (0 à 3) et l'évalue
    par rapport à la vérité terrain `fraude`.
    """
    out = df.copy()

    # R1 : Absence de pièce justificative
    out["r1_sans_justif"] = (out["sans_justif"] == 1).astype(int)

    # R2 : Dépassement supérieur à 3 fois la moyenne habituelle du salarié
    out["r2_montant_3x"] = (out["montant"] > 3.0 * out["montant_moyen_salarie"]).astype(int)

    # R3 : Transaction enregistrée un samedi (5) ou un dimanche (6)
    out["r3_weekend"] = (out["est_weekend"] == 1).astype(int)

    # Score de suspicion combiné = nombre total de règles déclenchées (0 à 3)
    out["score_regles"] = (
        out["r1_sans_justif"] + out["r2_montant_3x"] + out["r3_weekend"]
    ).astype(int)

    out["alerte_regles"] = (out["score_regles"] >= combined_threshold).astype(int)

    y_true = out["fraude"]
    rule_metrics = [
        compute_binary_metrics(y_true, out["r1_sans_justif"], "R1 – Justificatif manquant"),
        compute_binary_metrics(y_true, out["r2_montant_3x"], "R2 – Montant > 3× moyenne salarié"),
        compute_binary_metrics(y_true, out["r3_weekend"], "R3 – Dépense le week-end"),
    ]
    combined_metrics = compute_binary_metrics(
        y_true,
        out["alerte_regles"],
        f"Règles métier (score ≥ {combined_threshold})",
    )

    return BusinessRulesResult(
        df=out,
        rule_metrics=rule_metrics,
        combined_metrics=combined_metrics,
        threshold=combined_threshold,
    )


def run_mad_detection(
    df: pd.DataFrame,
    z_threshold: float = 3.5,
) -> MadResult:
    """
    Calcule la médiane et la MAD (Median Absolute Deviation) par catégorie,
    puis le Z-score robuste :
        zMAD = 0.6745 × (x - médiane) / MAD

    Signale toute transaction dont |zMAD| > 3.5 (seuil configurable).
    Gère de manière sûre les catégories dont la MAD est égale à 0.
    """
    out = df.copy()

    # Médiane par catégorie
    cat_medians = out.groupby("categorie")["montant"].transform("median")
    abs_deviation = (out["montant"] - cat_medians).abs()

    # MAD = médiane des écarts absolus à la médiane dans chaque catégorie
    out["_abs_dev"] = abs_deviation
    cat_mads = out.groupby("categorie")["_abs_dev"].transform("median")
    out.drop(columns=["_abs_dev"], inplace=True)

    out["mediane_categorie"] = cat_medians
    out["mad_categorie"] = cat_mads

    # Gestion sécurisée de MAD == 0 : éviter division par zéro, NaN ou infini.
    # Lorsque MAD == 0 (plus de 50 % des notes d'une catégorie ont le même montant),
    # le score zMAD est fixé à 0.0 et la catégorie est signalée pour contrôle.
    mad_positive = cat_mads > 0
    z_mad = np.zeros(len(out), dtype="float64")
    z_mad[mad_positive] = (
        MAD_NORMAL_CONSTANT
        * (out.loc[mad_positive, "montant"] - cat_medians.loc[mad_positive])
        / cat_mads.loc[mad_positive]
    )

    out["z_mad"] = z_mad
    out["abs_z_mad"] = np.abs(z_mad)
    out["alerte_mad"] = (out["abs_z_mad"] > z_threshold).astype(int)

    # Tableau récapitulatif par catégorie
    category_stats = (
        out.groupby("categorie", as_index=False)
        .agg(
            effectif=("id_note", "count"),
            mediane=("mediane_categorie", "first"),
            mad=("mad_categorie", "first"),
            nb_alertes=("alerte_mad", "sum"),
            montant_max=("montant", "max"),
        )
        .sort_values(by="nb_alertes", ascending=False)
        .reset_index(drop=True)
    )
    category_stats["mad_nul"] = category_stats["mad"] == 0
    zero_mad_categories = category_stats.loc[
        category_stats["mad_nul"], "categorie"
    ].tolist()

    metrics = compute_binary_metrics(
        out["fraude"],
        out["alerte_mad"],
        "Score statistique MAD",
    )

    return MadResult(
        df=out,
        category_stats=category_stats,
        metrics=metrics,
        threshold=z_threshold,
        zero_mad_categories=zero_mad_categories,
    )


def run_isolation_forest(
    df: pd.DataFrame,
    contamination: float = 0.1,
    random_state: int = 42,
) -> IsolationForestResult:
    """
    Entraîne un modèle Isolation Forest non supervisé sur les 4 variables
    explicatives autorisées :
        - montant
        - ecart_profil = montant / montant_moyen_salarie
        - est_weekend
        - sans_justif

    Utilise `fit_predict()` : -1 => anomalie (1), 1 => normal (0).
    """
    # Vérification stricte de non-fuite de la variable cible
    if "fraude" in ISOF_FEATURES:
        raise ValueError("La colonne `fraude` ne doit jamais être utilisée comme variable d'entrée.")

    out = df.copy()
    X = out[ISOF_FEATURES].astype(float)

    model = IsolationForest(
        contamination=contamination,
        random_state=random_state,
        n_estimators=200,
    )

    # Prédiction brute : -1 pour anomalie, 1 pour observation normale
    raw_pred = model.fit_predict(X)
    out["if_prediction_brute"] = raw_pred
    out["alerte_if"] = np.where(raw_pred == -1, 1, 0).astype(int)

    # Score d'anomalie inversé : plus la valeur est élevée, plus la note est atypique
    out["if_score_anomalie"] = -model.decision_function(X)

    metrics = compute_binary_metrics(
        out["fraude"],
        out["alerte_if"],
        "Isolation Forest (ML)",
    )

    return IsolationForestResult(
        df=out,
        metrics=metrics,
        features_used=list(ISOF_FEATURES),
        contamination=contamination,
        random_state=random_state,
    )


def run_all_detections(
    df: pd.DataFrame,
    rules_threshold: int = 1,
    mad_threshold: float = 3.5,
    if_contamination: float = 0.1,
    if_random_state: int = 42,
) -> Dict[str, object]:
    """
    Exécute les trois approches de détection sur le même DataFrame
    et consolide les indicateurs de suspicion globaux par transaction.
    """
    rules_res = run_business_rules(df, combined_threshold=rules_threshold)
    mad_res = run_mad_detection(df, z_threshold=mad_threshold)
    if_res = run_isolation_forest(
        df,
        contamination=if_contamination,
        random_state=if_random_state,
    )

    merged = df.copy()
    for col in [
        "r1_sans_justif",
        "r2_montant_3x",
        "r3_weekend",
        "score_regles",
        "alerte_regles",
    ]:
        merged[col] = rules_res.df[col].values

    for col in ["mediane_categorie", "mad_categorie", "z_mad", "abs_z_mad", "alerte_mad"]:
        merged[col] = mad_res.df[col].values

    for col in ["if_prediction_brute", "alerte_if", "if_score_anomalie"]:
        merged[col] = if_res.df[col].values

    # Nombre de méthodes ayant signalé la transaction (0 à 3)
    merged["nb_methodes_alerte"] = (
        merged["alerte_regles"] + merged["alerte_mad"] + merged["alerte_if"]
    ).astype(int)
    merged["est_suspecte"] = (merged["nb_methodes_alerte"] >= 1).astype(int)

    comparison_df = pd.DataFrame(
        [
            rules_res.combined_metrics.to_dict(),
            mad_res.metrics.to_dict(),
            if_res.metrics.to_dict(),
        ]
    )

    return {
        "df": merged,
        "rules": rules_res,
        "mad": mad_res,
        "isolation_forest": if_res,
        "comparison_df": comparison_df,
    }
