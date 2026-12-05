"""
Module de calcul des métriques d'évaluation des détecteurs de fraude.

La vérité terrain (`fraude`) est uniquement utilisée ici, a posteriori,
pour mesurer la performance des méthodes de détection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


@dataclass
class DetectionMetrics:
    """Métriques de performance binaire d'un détecteur."""

    method_name: str
    alerts: int
    detected_frauds: int
    total_frauds: int
    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    f1_score: float
    cm: np.ndarray

    def to_dict(self) -> Dict[str, object]:
        """Convertit les métriques en dictionnaire prêt pour un tableau Pandas."""
        return {
            "Méthode": self.method_name,
            "Nombre d'alertes": self.alerts,
            "Fraudes détectées (VP)": self.detected_frauds,
            "Précision": self.precision,
            "Rappel": self.recall,
            "Score F1": self.f1_score,
        }


def compute_binary_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    method_name: str,
) -> DetectionMetrics:
    """
    Calcule la matrice de confusion, la précision, le rappel et le score F1.

    Paramètres
    ----------
    y_true : array-like
        Étiquettes réelles (0 = normal, 1 = fraude).
    y_pred : array-like
        Prédictions du détecteur (0 = normal, 1 = alerte).
    method_name : str
        Libellé de la méthode évaluée.
    """
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)

    # Matrice de confusion 2x2 garantie même si une classe est absente des prédictions
    cm = confusion_matrix(y_t, y_p, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    alerts = int(y_p.sum())
    total_frauds = int(y_t.sum())

    # Calcul sécurisé contre les divisions par zéro
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1_score = (
        float(2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )

    return DetectionMetrics(
        method_name=method_name,
        alerts=alerts,
        detected_frauds=tp,
        total_frauds=total_frauds,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=precision,
        recall=recall,
        f1_score=f1_score,
        cm=cm,
    )
