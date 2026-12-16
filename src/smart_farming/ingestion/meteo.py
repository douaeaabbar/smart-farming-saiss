"""T12 - Météo Open-Meteo : pluie, ET0, bilan hydrique sur 30 jours et écart à la normale.

Lancer depuis la racine du projet :
    uv run python -m smart_farming.ingestion.meteo
"""

from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

URL = "https://archive-api.open-meteo.com/v1/archive"
CENTRE_AOI = (33.93, -5.21)  # (latitude, longitude) du centre de config/aoi.geojson
DEBUT, FIN = "2020-09-01", "2026-06-30"
VARIABLES = {
    "precipitation_sum": "pluie",
    "et0_fao_evapotranspiration": "et0",
    "temperature_2m_max": "tmax",
    "temperature_2m_min": "tmin",
}
FENETRE = 30  # jours du bilan hydrique glissant
SAISON_EN_COURS = 2025  # saison septembre 2025 -> août 2026
ECART_MIN = 5.0  # mm : plancher de l'écart habituel du bilan (même idée qu'en T10)
ORDRE_MOIS = [9, 10, 11, 12, 1, 2, 3, 4, 5, 6]

FICHIER_BRUT = Path("data/raw/meteo/meteo_journaliere.csv")
FICHIER_METEO = Path("data/processed/meteo/meteo_bilan.parquet")
FICHIER_MENSUEL = Path("reports/meteo_mensuelle.csv")
FIGURE_CUMUL = Path("reports/meteo_cumul_pluie.png")


def telecharger() -> pd.DataFrame:
    """Une ligne par jour : date, pluie, et0, tmax, tmin."""
    parametres = {
        "latitude": CENTRE_AOI[0],
        "longitude": CENTRE_AOI[1],
        "start_date": DEBUT,
        "end_date": FIN,
        "daily": ",".join(VARIABLES),
        "timezone": "Africa/Casablanca",
    }
    reponse = httpx.get(URL, params=parametres, timeout=60)
    reponse.raise_for_status()
    df = pd.DataFrame(reponse.json()["daily"]).rename(columns={"time": "date", **VARIABLES})
    df["date"] = pd.to_datetime(df["date"])
    return df


def saison(dates: pd.Series) -> pd.Series:
    """Année de début de la saison agricole (septembre -> août) : sept. 2025 -> 2025."""
    return dates.dt.year.where(dates.dt.month >= 9, dates.dt.year - 1)


def bilan_glissant(df: pd.DataFrame, fenetre: int = FENETRE) -> pd.Series:
    """Pluie - ET0 cumulées sur les `fenetre` derniers jours (mm). Négatif = déficit."""
    return (df["pluie"] - df["et0"]).rolling(fenetre, min_periods=fenetre).sum()


def ajouter_zscore(df: pd.DataFrame) -> pd.DataFrame:
    """Compare le bilan de chaque jour à la normale du même jour sur les saisons passées."""
    df = df.copy()
    df["jour"] = df["date"].dt.strftime("%m-%d")
    passe = df[df["saison"] < SAISON_EN_COURS]
    normale = passe.groupby("jour")["bilan_30j"].agg(["mean", "std"])
    normale.columns = ["bilan_normal", "bilan_ecart"]
    df = df.join(normale, on="jour")
    df["z_bilan"] = (df["bilan_30j"] - df["bilan_normal"]) / np.maximum(
        df["bilan_ecart"], ECART_MIN
    )
    return df


def resume_mensuel(df: pd.DataFrame) -> pd.DataFrame:
    """Pluie et ET0 de chaque mois de la saison en cours, face à la moyenne des saisons passées."""
    mois = df["date"].dt.month.rename("mois")
    mensuel = df.groupby(["saison", mois])[["pluie", "et0"]].sum()
    courant = mensuel.loc[SAISON_EN_COURS]
    normale = mensuel.drop(SAISON_EN_COURS, level="saison").groupby("mois").mean()
    resume = pd.DataFrame(
        {
            "pluie_2025_26": courant["pluie"],
            "pluie_normale": normale["pluie"],
            "et0_2025_26": courant["et0"],
            "et0_normale": normale["et0"],
        }
    )
    return resume.reindex(ORDRE_MOIS).round(1)


def tracer_cumul_pluie(df: pd.DataFrame, fichier: Path) -> None:
    """Pluie cumulée depuis le 1er septembre, une courbe par saison."""
    fig = Figure(figsize=(10, 5))
    ax = fig.subplots()
    for annee, groupe in df.groupby("saison"):
        jours = (groupe["date"] - pd.Timestamp(annee, 9, 1)).dt.days
        en_cours = annee == SAISON_EN_COURS
        ax.plot(
            jours,
            groupe["pluie"].cumsum(),
            label=f"{annee}-{annee + 1}",
            linewidth=3 if en_cours else 1,
            color="black" if en_cours else None,
        )
    ax.set_xlabel("Jours depuis le 1er septembre")
    ax.set_ylabel("Pluie cumulée (mm)")
    ax.set_title("Pluie cumulée par saison au centre de la zone d'étude (Open-Meteo)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(fichier, dpi=120, bbox_inches="tight")


def main() -> None:
    brut = telecharger()
    FICHIER_BRUT.parent.mkdir(parents=True, exist_ok=True)
    brut.to_csv(FICHIER_BRUT, index=False)
    print(f"Météo téléchargée : {len(brut)} jours, du {DEBUT} au {FIN}")

    df = brut.assign(saison=saison(brut["date"]), bilan_30j=bilan_glissant(brut))
    df = ajouter_zscore(df)
    FICHIER_METEO.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(FICHIER_METEO)

    resume = resume_mensuel(df)
    FICHIER_MENSUEL.parent.mkdir(parents=True, exist_ok=True)
    resume.to_csv(FICHIER_MENSUEL)
    tracer_cumul_pluie(df, FIGURE_CUMUL)

    print("\nPluie et ET0 mensuelles (mm), saison 2025-26 face à la normale :")
    print(resume.to_string())
    automne = resume.loc[[10, 11]]
    print(
        f"\nOctobre-novembre 2025 : {automne['pluie_2025_26'].sum():.0f} mm de pluie "
        f"pour une normale de {automne['pluie_normale'].sum():.0f} mm"
    )


if __name__ == "__main__":
    main()
