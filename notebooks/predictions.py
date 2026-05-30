"""
Chargement des modèles ARIMA (.pkl) et génération des prévisions
"""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path


# ---------------------------------------------------------------------------
# 1. Chargement du modèle
# ---------------------------------------------------------------------------

def charger_modele(entreprise: str, models_dir: Path):
    """
    Charge le fichier .pkl ARIMA pour une entreprise donnée.

    Args:
        entreprise  : nom de l'entreprise (ex. 'SIAME', 'SAH')
        models_dir  : chemin vers le dossier models/ (pathlib.Path)

    Returns:
        modèle ARIMA chargé, ou None si le fichier est introuvable
    """
    path = models_dir / f"{entreprise}_ARIMA.pkl"
    if not path.exists():
        return None
    try:
        return joblib.load(path)
    except Exception as e:
        raise RuntimeError(f"Erreur lors du chargement de {path.name} : {e}")


# ---------------------------------------------------------------------------
# 2. Liste des entreprises disponibles
# ---------------------------------------------------------------------------

def entreprises_disponibles(models_dir: Path) -> list[str]:
    """
    Retourne la liste des entreprises pour lesquelles un .pkl existe.

    Args:
        models_dir : chemin vers le dossier models/

    Returns:
        liste de noms d'entreprises triés
    """
    return sorted([
        p.stem.replace("_ARIMA", "")
        for p in models_dir.glob("*_ARIMA.pkl")
    ])


# ---------------------------------------------------------------------------
# 3. Génération des prévisions
# ---------------------------------------------------------------------------

def generer_previsions(model, horizon: int, conf_int: float = 0.95) -> pd.DataFrame:
    """
    Génère les prévisions sur `horizon` jours ouvrables.

    Args:
        model     : modèle ARIMA chargé via charger_modele()
        horizon   : nombre de jours ouvrables à prévoir (5–60)
        conf_int  : niveau de confiance pour l'intervalle (défaut 95%)

    Returns:
        DataFrame avec colonnes : date, prevision, lower_95, upper_95
    """
    try:
        # pmdarima ARIMAResults -> predict avec intervalle de confiance
        forecast, conf = model.predict(
            n_periods=horizon,
            return_conf_int=True,
            alpha=1 - conf_int
        )
    except TypeError:
        # Fallback : statsmodels SARIMAX — pas de return_conf_int
        result = model.get_forecast(steps=horizon)
        forecast = result.predicted_mean.values
        ci = result.conf_int(alpha=1 - conf_int)
        conf = ci.values

    # Génération des dates ouvrables à partir d'aujourd'hui
    dates = pd.bdate_range(start=pd.Timestamp.today(), periods=horizon)

    df = pd.DataFrame({
        "date":       dates,
        "prevision":  np.round(forecast, 3),
        "lower_95":   np.round(conf[:, 0], 3),
        "upper_95":   np.round(conf[:, 1], 3),
    })
    return df


# ---------------------------------------------------------------------------
# 4. Métriques résumées
# ---------------------------------------------------------------------------

def metriques_prevision(df_prev: pd.DataFrame, dernier_cours: float) -> dict:
    """
    Calcule les métriques affichées dans les st.metric() du dashboard.

    Args:
        df_prev       : DataFrame retourné par generer_previsions()
        dernier_cours : dernier cours de clôture connu (float)

    Returns:
        dict avec clés : j1, j_horizon, variation_pct
    """
    j1        = df_prev["prevision"].iloc[0]
    j_horizon = df_prev["prevision"].iloc[-1]
    variation = ((j_horizon - dernier_cours) / dernier_cours) * 100

    return {
        "j1":           round(j1, 3),
        "j_horizon":    round(j_horizon, 3),
        "variation_pct": round(variation, 2),
    }