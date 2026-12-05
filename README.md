# Smart Expense Fraud Detection – Détection intelligente de notes de frais suspectes

Application web financière interactive développée avec **Python** et **Streamlit** pour l'analyse et la détection d'anomalies sur les notes de frais d'une entreprise marocaine fictive de 250 salariés (montants exprimés en dirhams marocains **DH**).

> **Avertissement pédagogique & conformité :** Toutes les données (`notes_de_frais.csv`) sont strictement fictives et destinées à un usage pédagogique. Une anomalie détectée par un outil statistique ou algorithmique n'est pas une preuve de fraude : toute transaction signalée doit impérativement faire l'objet d'une **vérification humaine**.

---

## Fonctionnalités et pages de l'application

1. **Tableau de bord** : indicateurs clés (montant total en DH, nombre de notes, transactions suspectes, statistiques par méthode), répartition par catégorie et évolution mensuelle (Plotly).
2. **Notes de frais** : registre interactif avec recherche, filtres dynamiques (salarié, catégorie, période, montant, présence de justificatif, statut d'alerte), mise en évidence des transactions suspectes et export CSV.
3. **Règles métier** : évaluation individuelle et combinée des règles :
   - **R1** : justificatif manquant
   - **R2** : montant > 3 × moyenne du salarié
   - **R3** : dépense effectuée le week-end (samedi ou dimanche)
4. **Détection statistique MAD** : calcul par catégorie de la médiane, de la MAD (*Median Absolute Deviation*) et du score robuste `zMAD = 0,6745 × (x - médiane) / MAD` avec seuil `|zMAD| > 3,5` et gestion sécurisée des cas où `MAD = 0`.
5. **Isolation Forest** : détection non supervisée (`contamination = 0.1`, `random_state = 42`) entraînée uniquement sur `montant`, `ecart_profil`, `est_weekend` et `sans_justif` (sans jamais inclure `fraude`), accompagnée de la matrice de confusion (Matplotlib) et de la visualisation de l'espace de décision (Plotly).
6. **Comparaison** : tableau comparatif complet (Précision, Rappel, Score F1, Nombre d'alertes), analyse de convergence entre méthodes et synthèse des forces et limites de chaque approche.

---

## Architecture du projet

```text
detection fraudes notes frais/
├── app.py                     # Point d'entrée Streamlit et navigation latérale
├── notes_de_frais.csv         # Jeu de données fictif (200 notes, dont 20 fraudes = 10 %)
├── requirements.txt           # Dépendances Python
├── README.md                  # Documentation d'installation et d'utilisation
├── scripts/
│   └── generate_data.py       # Script reproductible de génération du CSV fictif
├── src/
│   ├── __init__.py
│   ├── data_loader.py         # Chargement dynamique, validation et nettoyage du CSV
│   ├── detectors.py           # Règles métier, Score MAD et Isolation Forest
│   ├── metrics.py             # Matrice de confusion, Précision, Rappel, Score F1
│   ├── charts.py              # Visualisations Plotly et Matplotlib
│   ├── pages.py               # Rendu des 6 pages de l'application
│   └── styles.py              # Thème CSS bleu nuit / bleu clair et cartes KPI
└── tests/
    └── test_detection.py      # Tests unitaires (chargement, MAD=0, règles, ML)
```

---

## Installation et lancement en local

### 1. Prérequis
- Python 3.10 ou supérieur

### 2. Créer un environnement virtuel et installer les dépendances

Sous Windows (PowerShell) :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Sous macOS / Linux :

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Lancer l'application Streamlit

```powershell
python -m streamlit run app.py
```

> **Note Windows (OneDrive & Contrôle intelligent des applications) :** Si vous utilisez Windows 11 avec le *Contrôle intelligent des applications* (Smart App Control) activé, il est recommandé de placer l'environnement virtuel `.venv` (ou le projet) dans un dossier local hors OneDrive (ex. `C:\Users\saras\Projects\detection-fraudes-notes-frais`) et d'utiliser les versions compatibles épinglées dans `requirements.txt` (`numpy==2.1.3`, `scipy==1.14.1`, `scikit-learn==1.5.2`).

L'application s'ouvrira automatiquement dans votre navigateur à l'adresse `http://localhost:8501`.

### 4. Exécuter les tests unitaires (optionnel)

```powershell
pip install pytest
pytest -v
```

### 5. Régénérer les données fictives (optionnel)

```powershell
python scripts/generate_data.py
```

Vous pouvez également modifier `notes_de_frais.csv` ou téléverser un autre fichier CSV directement depuis la barre latérale : l'ensemble des tableaux, métriques et graphiques se mettront à jour dynamiquement.
