"""T13a - Simulateur de capteurs de sol : humidité et température, guidées par la vraie météo.

Lancer depuis la racine du projet :
    uv run python -m smart_farming.iot.simulateur
"""

from pathlib import Path

import numpy as np
import pandas as pd

from smart_farming.ingestion.meteo import FICHIER_METEO, SAISON_EN_COURS
from smart_farming.processing.zones import FICHIER_ZSCORES, zscore

NB_CAPTEURS = 12
GRAINE = 42
POINT_FLETRISSEMENT = 12.0  # % d'humidité : en dessous, la plante ne peut plus puiser l'eau
CAPACITE_AU_CHAMP = 32.0  # % d'humidité : sol plein après une bonne pluie
# coefficient cultural Kc : part de l'ET0 réellement consommée par la culture, selon le mois
KC = {9: 0.3, 10: 0.4, 11: 0.5, 12: 0.7, 1: 0.8, 2: 1.0, 3: 1.05, 4: 1.0, 5: 0.7, 6: 0.4}
KC_HORS_SAISON = 0.3  # juillet-août : sol nu ou chaumes
MOIS_IRRIGATION = {3, 4, 5, 6}
SEUIL_IRRIGATION = 0.4  # on irrigue quand la réserve tombe sous 40 %
DOSE_IRRIGATION = 25.0  # mm par arrosage
ECART_MIN_SOL = 2.0  # points d'humidité : plancher de l'écart habituel (même idée qu'en T10)

DOSSIER = Path("data/raw/iot")
FICHIER_CAPTEURS = DOSSIER / "capteurs.csv"
FICHIER_HORAIRE = DOSSIER / "mesures_horaires.parquet"
FICHIER_JOURNALIER = Path("data/processed/iot/sol_journalier.parquet")


def placer_capteurs(zones: list[str], nb: int = NB_CAPTEURS, graine: int = GRAINE) -> pd.DataFrame:
    """Choisit les zones équipées d'un capteur et les caractéristiques de chaque sol."""
    rng = np.random.default_rng(graine)
    return pd.DataFrame(
        {
            "capteur": [f"C{i + 1:02d}" for i in range(nb)],
            "h3": rng.choice(sorted(zones), size=nb, replace=False),
            "reserve_utile_mm": rng.uniform(60, 120, nb).round(0),  # sol plus ou moins profond
            "irrigue": rng.random(nb) < 1 / 3,  # environ un tiers des parcelles irriguées
        }
    )


def simuler_reserve(pluie, et0, mois, reserve_utile: float, irrigue: bool) -> np.ndarray:
    """Modèle du réservoir : chaque jour, + pluie (+ irrigation) - consommation, borné."""
    reserve = reserve_utile * 0.3  # sol plutôt sec à la fin de l'été
    resultat = np.empty(len(pluie))
    for i, (p, e, m) in enumerate(zip(pluie, et0, mois, strict=True)):
        reserve += p - KC.get(m, KC_HORS_SAISON) * e
        if irrigue and m in MOIS_IRRIGATION and reserve < SEUIL_IRRIGATION * reserve_utile:
            reserve += DOSE_IRRIGATION
        reserve = min(max(reserve, 0.0), reserve_utile)
        resultat[i] = reserve
    return resultat


def en_humidite(reserve, reserve_utile: float):
    """Réserve (mm) -> humidité du sol (%), entre point de flétrissement et capacité au champ."""
    return POINT_FLETRISSEMENT + (CAPACITE_AU_CHAMP - POINT_FLETRISSEMENT) * (
        reserve / reserve_utile
    )


def ajouter_z_sol(journalier: pd.DataFrame) -> pd.DataFrame:
    """Compare l'humidité de chaque capteur à sa normale du même jour sur les saisons passées."""
    df = journalier.copy()
    df["jour"] = df["date"].dt.strftime("%m-%d")
    passe = df[df["saison"] < SAISON_EN_COURS]
    normale = passe.groupby(["capteur", "jour"])["humidite"].agg(["mean", "std"])
    normale.columns = ["humidite_normale", "humidite_ecart"]
    df = df.join(normale, on=["capteur", "jour"])
    df["z_sol"] = zscore(
        df["humidite"], df["humidite_normale"], df["humidite_ecart"], ECART_MIN_SOL
    )
    return df


def mesures_horaires(journalier: pd.DataFrame, graine: int = GRAINE) -> pd.DataFrame:
    """Du jour à l'heure : humidité interpolée + petit bruit, température en courbe du jour."""
    rng = np.random.default_rng(graine)
    morceaux = []
    for capteur, groupe in journalier.groupby("capteur"):
        g = groupe.set_index("date")
        heures = pd.date_range(g.index.min(), g.index.max() + pd.Timedelta(hours=23), freq="h")
        h = pd.DataFrame(index=heures)
        humidite = g["humidite"].reindex(heures).interpolate(limit_direction="both")
        h["humidite_sol"] = humidite + rng.normal(0, 0.3, len(h))  # bruit du capteur
        jours = heures.normalize()
        tmin, tmax = g["tmin"].reindex(jours).to_numpy(), g["tmax"].reindex(jours).to_numpy()
        courbe = (1 + np.sin(2 * np.pi * (heures.hour - 9) / 24)) / 2  # 0 à 3 h, 1 à 15 h
        h["temperature"] = tmin + (tmax - tmin) * courbe
        h["capteur"], h["h3"] = capteur, groupe["h3"].iloc[0]
        morceaux.append(h.rename_axis("horodatage").reset_index())
    return pd.concat(morceaux, ignore_index=True).round({"humidite_sol": 2, "temperature": 1})


def main() -> None:
    meteo = pd.read_parquet(FICHIER_METEO)
    zones = pd.read_parquet(FICHIER_ZSCORES, columns=["h3"])["h3"].unique().tolist()
    capteurs = placer_capteurs(zones)

    lignes = []
    for c in capteurs.itertuples():
        reserve = simuler_reserve(
            meteo["pluie"].fillna(0).to_numpy(),
            meteo["et0"].fillna(0).to_numpy(),
            meteo["date"].dt.month.to_numpy(),
            c.reserve_utile_mm,
            c.irrigue,
        )
        lignes.append(
            pd.DataFrame(
                {
                    "date": meteo["date"],
                    "saison": meteo["saison"],
                    "capteur": c.capteur,
                    "h3": c.h3,
                    "humidite": en_humidite(reserve, c.reserve_utile_mm),
                    "tmin": meteo["tmin"],
                    "tmax": meteo["tmax"],
                }
            )
        )
    journalier = ajouter_z_sol(pd.concat(lignes, ignore_index=True))
    saison = journalier[journalier["saison"] == SAISON_EN_COURS]
    horaire = mesures_horaires(saison)

    DOSSIER.mkdir(parents=True, exist_ok=True)
    FICHIER_JOURNALIER.parent.mkdir(parents=True, exist_ok=True)
    capteurs.to_csv(FICHIER_CAPTEURS, index=False)
    horaire.to_parquet(FICHIER_HORAIRE)
    journalier.to_parquet(FICHIER_JOURNALIER)

    print(f"{len(capteurs)} capteurs, {len(horaire)} mesures horaires sur la saison 2025-26")
    resume = saison.groupby("capteur").agg(
        humidite_min=("humidite", "min"), humidite_moy=("humidite", "mean")
    )
    octobre = saison[saison["date"].dt.month == 10]
    resume["z_sol_octobre"] = octobre.groupby("capteur")["z_sol"].mean()
    resume = capteurs.set_index("capteur")[["irrigue"]].join(resume)
    print(resume.round(1).to_string())


if __name__ == "__main__":
    main()
