"""T11 - Score de risque de 0 à 100 par zone H3 et export GeoJSON des zones orange et rouges.

Lancer depuis la racine du projet :
    uv run python -m smart_farming.risk.score
"""

import json
from pathlib import Path

import h3
import numpy as np
import pandas as pd

from smart_farming.ingestion.meteo import FICHIER_METEO
from smart_farming.iot.simulateur import FICHIER_JOURNALIER as FICHIER_SOL
from smart_farming.processing.zones import FICHIER_ZSCORES

# poids de chaque composante (spécification, section 9) ; "meteo" = météo et sol
POIDS = {"vigueur": 0.30, "eau": 0.30, "meteo": 0.25, "ia": 0.15}
# colonne de z-score utilisée par chaque composante ; l'IA arrivera avec T8-T9
SOURCES = {"vigueur": "z_ndvi", "eau": "z_ndmi", "meteo": "z_bilan"}
CAUSES = {
    "vigueur": "végétation plus faible que la normale",
    "eau": "stress hydrique des feuilles",
    "meteo": "manque d'eau (pluie, sol)",
    "ia": "anomalie détectée par l'IA",
}
NIVEAUX = ["vert", "orange", "rouge"]
SEUILS = [40, 70]  # vert 0-39, orange 40-69, rouge 70-100

DOSSIER_SORTIE = Path("data/processed/risque")
FICHIER_SCORES = DOSSIER_SORTIE / "scores_h3.parquet"
FICHIER_GEOJSON = DOSSIER_SORTIE / "zones_risque.geojson"


def note_depuis_z(z) -> np.ndarray:
    """0 = normal ou mieux, 1 = au moins 3 écarts habituels sous la normale."""
    return np.clip(-np.asarray(z, dtype=float) / 3, 0, 1)


def score_risque(notes: pd.DataFrame) -> pd.Series:
    """Moyenne pondérée des notes disponibles, sur 100 ; une note absente ne compte pas."""
    poids = pd.Series(POIDS)[notes.columns]
    total = (notes.fillna(0) * poids).sum(axis=1)
    poids_utilises = (notes.notna() * poids).sum(axis=1)
    score = 100 * total / poids_utilises
    return score.where(notes["vigueur"].notna())  # sans image claire de la zone : pas de score


def niveau(score: pd.Series) -> pd.Series:
    """0 = vert, 1 = orange, 2 = rouge ; vide quand il n'y a pas de score."""
    return pd.Series(np.digitize(score, SEUILS), index=score.index).where(score.notna())


def niveau_confirme(niveaux: pd.Series) -> pd.Series:
    """Niveau atteint sur deux dates claires de suite (niveaux d'UNE zone, triés par date)."""
    precedent = niveaux.ffill().shift(1).fillna(0)  # dernière date claire avant celle-ci
    return np.minimum(niveaux, precedent).where(niveaux.notna())


def combiner_meteo_sol(note_meteo, note_sol) -> np.ndarray:
    """Moyenne de la note météo et de la note du capteur ; météo seule sans capteur."""
    note_meteo, note_sol = np.asarray(note_meteo, float), np.asarray(note_sol, float)
    return np.where(np.isnan(note_sol), note_meteo, (note_meteo + note_sol) / 2)


def cause_principale(notes: pd.DataFrame) -> pd.Series:
    """La composante qui pèse le plus dans le score."""
    contributions = notes.fillna(0) * pd.Series(POIDS)[notes.columns]
    return contributions.idxmax(axis=1).map(CAUSES)


def ecrire_zones_risque(df: pd.DataFrame, fichier: Path) -> int:
    """GeoJSON des zones orange et rouges confirmées, une entité par zone et par date."""
    entites = []
    for ligne in df[df["niveau_confirme"] >= 1].itertuples():
        contour = [[lon, lat] for lat, lon in h3.cell_to_boundary(ligne.h3)]
        contour.append(contour[0])
        entites.append(
            {
                "type": "Feature",
                "properties": {
                    "h3": ligne.h3,
                    "date": ligne.date.strftime("%Y-%m-%d"),
                    "score": float(ligne.score),
                    "niveau": NIVEAUX[int(ligne.niveau_confirme)],
                    "cause": ligne.cause,
                },
                "geometry": {"type": "Polygon", "coordinates": [contour]},
            }
        )
    collection = {"type": "FeatureCollection", "features": entites}
    fichier.write_text(json.dumps(collection, ensure_ascii=False), encoding="utf-8")
    return len(entites)


def main() -> None:
    zones = pd.read_parquet(FICHIER_ZSCORES)
    meteo = pd.read_parquet(FICHIER_METEO)[["date", "bilan_30j", "z_bilan"]]
    sol = pd.read_parquet(FICHIER_SOL, columns=["date", "h3", "humidite", "z_sol"])
    df = zones.merge(meteo, on="date", how="left")  # même météo pour toutes les zones (1 point)
    df = df.merge(sol, on=["date", "h3"], how="left")  # capteur : seulement 12 zones équipées

    notes = pd.DataFrame({nom: note_depuis_z(df[col]) for nom, col in SOURCES.items()})
    df["note_sol"] = note_depuis_z(df["z_sol"])
    notes["meteo"] = combiner_meteo_sol(notes["meteo"], df["note_sol"])
    notes["ia"] = np.nan  # pas encore de modèle d'IA branché sur les zones
    notes.index = df.index
    for nom in notes.columns:
        df[f"note_{nom}"] = notes[nom]

    df["score"] = score_risque(notes).round(1)
    df["niveau"] = niveau(df["score"])
    df["cause"] = cause_principale(notes).where(df["score"] >= SEUILS[0], "aucune")
    df = df.sort_values(["h3", "date"])
    df["niveau_confirme"] = df.groupby("h3")["niveau"].transform(niveau_confirme)

    DOSSIER_SORTIE.mkdir(parents=True, exist_ok=True)
    df.to_parquet(FICHIER_SCORES)
    nb = ecrire_zones_risque(df, FICHIER_GEOJSON)
    print(f"Scores : {df['score'].notna().sum()} (zone, date) ; zones à risque exportées : {nb}")

    # contrôle : part des zones orange et rouges confirmées, mois par mois
    valides = df.dropna(subset=["niveau_confirme"])
    mois = valides["date"].dt.to_period("M").rename("mois")
    resume = valides.groupby(mois)["niveau_confirme"].agg(
        part_orange=lambda n: (n == 1).mean(), part_rouge=lambda n: (n == 2).mean()
    )
    alertes = valides[valides["niveau_confirme"] >= 1]
    resume["cause_principale"] = alertes.groupby(alertes["date"].dt.to_period("M"))["cause"].agg(
        lambda c: c.mode().iloc[0]
    )
    print(resume.round(2).fillna("-").to_string())


if __name__ == "__main__":
    main()
