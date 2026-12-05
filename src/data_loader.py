"""
Module de chargement, validation et préparation des données de notes de frais.

Gère la lecture dynamique du fichier CSV, la vérification du schéma attendu,
le nettoyage des valeurs invalides et l'ingénierie des variables de base
(sans jamais utiliser la colonne cible `fraude` comme variable explicative).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import IO, List, Tuple, Union

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: List[str] = [
    "id_note",
    "salarie_id",
    "date",
    "categorie",
    "montant",
    "justificatif",
    "montant_moyen_salarie",
    "fraude",
]


@dataclass
class DataLoadResult:
    """Résultat structuré du chargement et de la validation du CSV."""

    df: pd.DataFrame
    warnings: List[str]
    total_raw_rows: int
    dropped_rows: int


class DataValidationError(Exception):
    """Exception levée lorsque le fichier CSV est introuvable ou structurellement invalide."""


def _parse_bool_flag(series: pd.Series, true_tokens: set[str], false_tokens: set[str]) -> pd.Series:
    """Convertit une colonne hétérogène (Oui/Non, 1/0, True/False) en booléen strict (ou NaN si invalide)."""
    normalized = series.astype(str).str.strip().str.lower()
    result = pd.Series(np.nan, index=series.index, dtype="float64")
    result[normalized.isin(true_tokens)] = 1.0
    result[normalized.isin(false_tokens)] = 0.0
    return result


def load_expense_data(
    source: Union[str, Path, IO[bytes]],
) -> DataLoadResult:
    """
    Charge et valide dynamiquement le jeu de données des notes de frais.

    Paramètres
    ----------
    source : str | Path | IO[bytes]
        Chemin vers le fichier CSV ou flux binaire (ex. fichier téléversé via Streamlit).

    Retourne
    -------
    DataLoadResult
        DataFrame nettoyé prêt pour l'analyse et liste éventuelle d'avertissements.
    """
    warnings: List[str] = []

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise DataValidationError(
                f"Le fichier de données est introuvable : `{path}`."
            )
        if not path.is_file():
            raise DataValidationError(
                f"Le chemin spécifié n'est pas un fichier valide : `{path}`."
            )

    try:
        raw_df = pd.read_csv(source, encoding="utf-8-sig")
    except FileNotFoundError as exc:
        raise DataValidationError(f"Fichier CSV introuvable : {exc}") from exc
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError("Le fichier CSV est vide.") from exc
    except UnicodeDecodeError:
        # Repli sur latin-1 si le CSV a été exporté depuis Excel sous Windows
        if hasattr(source, "seek"):
            source.seek(0)
        try:
            raw_df = pd.read_csv(source, encoding="latin-1")
            warnings.append("Encodage détecté automatiquement en Latin-1 lors de la lecture du CSV.")
        except Exception as exc:
            raise DataValidationError(f"Impossible de décoder le fichier CSV : {exc}") from exc
    except Exception as exc:
        raise DataValidationError(f"Erreur lors de la lecture du fichier CSV : {exc}") from exc

    # Nettoyage des noms de colonnes (espaces parasites éventuels)
    raw_df.columns = [str(col).strip() for col in raw_df.columns]
    total_raw_rows = len(raw_df)

    if total_raw_rows == 0:
        raise DataValidationError("Le fichier CSV ne contient aucune ligne de données.")

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in raw_df.columns]
    if missing_cols:
        raise DataValidationError(
            "Colonnes obligatoires manquantes dans le fichier CSV : "
            + ", ".join(missing_cols)
        )

    df = raw_df.copy()

    # Validation des identifiants et catégories
    df["id_note"] = df["id_note"].astype(str).str.strip()
    df["salarie_id"] = df["salarie_id"].astype(str).str.strip()
    df["categorie"] = df["categorie"].astype(str).str.strip()

    # Conversion sécurisée des dates
    parsed_dates = pd.to_datetime(df["date"], errors="coerce")
    invalid_dates = int(parsed_dates.isna().sum())
    if invalid_dates > 0:
        warnings.append(
            f"{invalid_dates} ligne(s) ignorée(s) en raison d'une date invalide ou manquante."
        )
    df["date"] = parsed_dates

    # Conversion sécurisée des montants numériques
    df["montant"] = pd.to_numeric(df["montant"], errors="coerce")
    df["montant_moyen_salarie"] = pd.to_numeric(df["montant_moyen_salarie"], errors="coerce")

    invalid_amounts = int((df["montant"].isna() | (df["montant"] <= 0)).sum())
    if invalid_amounts > 0:
        warnings.append(
            f"{invalid_amounts} ligne(s) ignorée(s) en raison d'un montant manquant, non numérique ou <= 0."
        )

    invalid_baselines = int(
        (df["montant_moyen_salarie"].isna() | (df["montant_moyen_salarie"] <= 0)).sum()
    )
    if invalid_baselines > 0:
        warnings.append(
            f"{invalid_baselines} ligne(s) ignorée(s) en raison d'un montant moyen salarié invalide ou <= 0."
        )

    # Normalisation de `justificatif` (Oui/Non, 1/0, True/False)
    justif_flag = _parse_bool_flag(
        df["justificatif"],
        true_tokens={"oui", "yes", "1", "true", "vrai", "o"},
        false_tokens={"non", "no", "0", "false", "faux", "n"},
    )
    invalid_justif = int(justif_flag.isna().sum())
    if invalid_justif > 0:
        warnings.append(
            f"{invalid_justif} ligne(s) ignorée(s) en raison d'une valeur de justificatif non reconnue."
        )

    # Normalisation de la vérité terrain `fraude` (utilisée UNIQUEMENT pour l'évaluation)
    fraude_flag = _parse_bool_flag(
        df["fraude"],
        true_tokens={"1", "1.0", "oui", "yes", "true", "vrai"},
        false_tokens={"0", "0.0", "non", "no", "false", "faux"},
    )
    invalid_fraude = int(fraude_flag.isna().sum())
    if invalid_fraude > 0:
        warnings.append(
            f"{invalid_fraude} ligne(s) ignorée(s) en raison d'une étiquette `fraude` invalide."
        )

    # Filtrage des lignes valides
    valid_mask = (
        df["id_note"].ne("")
        & df["id_note"].ne("nan")
        & df["salarie_id"].ne("")
        & df["salarie_id"].ne("nan")
        & df["categorie"].ne("")
        & df["categorie"].ne("nan")
        & df["date"].notna()
        & df["montant"].notna()
        & (df["montant"] > 0)
        & df["montant_moyen_salarie"].notna()
        & (df["montant_moyen_salarie"] > 0)
        & justif_flag.notna()
        & fraude_flag.notna()
    )

    df = df.loc[valid_mask].copy()
    dropped_rows = total_raw_rows - len(df)

    if df.empty:
        raise DataValidationError(
            "Aucune ligne valide ne subsiste après le contrôle qualité du fichier CSV."
        )

    # Colonnes normalisées et variables dérivées (sans fuite de la colonne `fraude`)
    df["a_justificatif"] = justif_flag.loc[df.index].astype(int)
    df["justificatif"] = np.where(df["a_justificatif"] == 1, "Oui", "Non")
    df["sans_justif"] = (1 - df["a_justificatif"]).astype(int)

    # Vérité terrain strictement réservée aux métriques d'évaluation
    df["fraude"] = fraude_flag.loc[df.index].astype(int)

    # Variables temporelles et d'écart au profil salarié
    df["jour_semaine"] = df["date"].dt.dayofweek  # 0=Lundi ... 5=Samedi, 6=Dimanche
    df["est_weekend"] = (df["jour_semaine"] >= 5).astype(int)
    df["mois"] = df["date"].dt.to_period("M").astype(str)
    df["ecart_profil"] = df["montant"] / df["montant_moyen_salarie"]

    # Tri chronologique décroissant par défaut pour l'affichage
    df = df.sort_values(by=["date", "id_note"], ascending=[False, True]).reset_index(drop=True)

    return DataLoadResult(
        df=df,
        warnings=warnings,
        total_raw_rows=total_raw_rows,
        dropped_rows=dropped_rows,
    )
