"""T10a - Référence historique : médianes mensuelles du NDVI et du NDMI sur 5 saisons passées.

Lancer depuis la racine du projet :
    uv run python -m smart_farming.ingestion.historique
"""

import calendar
import os
import shutil
import time
from pathlib import Path

import pandas as pd
import xarray as xr

from smart_farming.ingestion.sentinel import CLASSES_CLAIRES, charger, chercher_images
from smart_farming.processing.indices import en_reflectance, indice_normalise

# GDAL (qui lit les images à distance) réessaie lui-même les morceaux qui échouent
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "5")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "3")

SAISONS = [2020, 2021, 2022, 2023, 2024]  # 2020 = saison octobre 2020 -> juin 2021
MOIS_SAISON = [10, 11, 12, 1, 2, 3, 4, 5, 6]
BANDES = ["B04", "B08", "B11", "SCL"]
NUAGES_MAX = 50  # plus tolérant que pour la saison en cours : la médiane absorbe les nuages
DOSSIER_SORTIE = Path("data/raw/historique")
NB_ESSAIS = 5


def mois_de_la_saison(debut: int) -> list[tuple[int, int]]:
    """(année, mois) des 9 mois d'une saison : octobre de `debut` -> juin de `debut + 1`."""
    return [(debut if m >= 10 else debut + 1, m) for m in MOIS_SAISON]


def decalage_selon_version(version: str) -> int:
    """Le décalage de +1000 n'existe que depuis la version de traitement 04.00 (janvier 2022)."""
    return 1000 if float(version) >= 4.0 else 0


def medianes_du_mois(cube: xr.Dataset, decalages: xr.DataArray) -> xr.Dataset:
    """Médiane du NDVI et du NDMI sur toutes les dates du mois, nuages masqués."""
    clair = cube["SCL"].isin(CLASSES_CLAIRES)
    r = {b: en_reflectance(cube[b], decalages).where(clair) for b in ["B04", "B08", "B11"]}
    indices = xr.Dataset(
        {
            "ndvi": indice_normalise(r["B08"], r["B04"]),
            "ndmi": indice_normalise(r["B08"], r["B11"]),
        }
    )
    if indices.chunks:  # avec dask, la médiane demande toutes les dates dans un seul morceau
        indices = indices.chunk({"time": -1})
    return indices.median("time")


def traiter_mois(annee: int, mois: int) -> None:
    fichier = DOSSIER_SORTIE / f"{annee}-{mois:02d}.zarr"
    if fichier.exists():  # reprise : un mois déjà fait est sauté
        print(f"{annee}-{mois:02d} : déjà fait", flush=True)
        return

    dernier_jour = calendar.monthrange(annee, mois)[1]
    periode = f"{annee}-{mois:02d}-01/{annee}-{mois:02d}-{dernier_jour}"
    images = chercher_images(periode, NUAGES_MAX)
    if not images:
        print(f"{annee}-{mois:02d} : aucune image", flush=True)
        return

    # bon décalage pour chaque date, selon la version de traitement de l'image
    versions = {img.datetime.date(): img.properties["s2:processing_baseline"] for img in images}
    cube = charger(images, BANDES)
    decalages = xr.DataArray(
        [decalage_selon_version(versions[pd.Timestamp(t).date()]) for t in cube["time"].values],
        dims="time",
        coords={"time": cube["time"]},
    )

    debut = time.time()
    medianes = medianes_du_mois(cube, decalages).expand_dims(time=[pd.Timestamp(annee, mois, 1)])
    temporaire = fichier.with_suffix(".tmp")
    medianes.to_zarr(temporaire, mode="w")  # écrit d'abord à côté...
    temporaire.rename(fichier)  # ...puis renomme : jamais de fichier à moitié écrit

    # on relit le petit fichier écrit, en entier : pas de nouveau téléchargement
    ndvi = xr.open_zarr(fichier)["ndvi"].load()
    print(
        f"{annee}-{mois:02d} : {cube.sizes['time']} dates, "
        f"{time.time() - debut:.0f} s, NDVI médian {float(ndvi.median()):.2f}",
        flush=True,
    )


def main() -> None:
    DOSSIER_SORTIE.mkdir(parents=True, exist_ok=True)
    echecs = []
    debut = time.time()
    for saison in SAISONS:
        for annee, mois in mois_de_la_saison(saison):
            for essai in range(1, NB_ESSAIS + 1):
                try:
                    traiter_mois(annee, mois)
                    break
                except Exception as erreur:  # connexion instable, lien expiré : on réessaie
                    print(f"{annee}-{mois:02d} : essai {essai} échoué ({erreur})", flush=True)
                    shutil.rmtree(DOSSIER_SORTIE / f"{annee}-{mois:02d}.tmp", ignore_errors=True)
                    time.sleep(30)
            else:
                echecs.append(f"{annee}-{mois:02d}")
    print(f"Terminé en {(time.time() - debut) / 60:.0f} min. Mois en échec : {echecs or 'aucun'}")


if __name__ == "__main__":
    main()
