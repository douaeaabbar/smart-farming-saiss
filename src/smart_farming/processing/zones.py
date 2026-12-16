"""T10b - Zones hexagonales H3 et z-score du NDVI et du NDMI par rapport aux 5 saisons passées.

Lancer depuis la racine du projet :
    uv run python -m smart_farming.processing.zones
"""

import json
from pathlib import Path

import h3
import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Transformer

from smart_farming.ingestion.historique import DOSSIER_SORTIE as DOSSIER_HISTORIQUE
from smart_farming.processing.indices import FICHIER_INDICES
from smart_farming.visualisation import CRS_CARTE, CRS_CUBE

RESOLUTION_H3 = 8  # hexagones d'environ 0,74 km² (environ 1 850 pixels de 20 m)
PIXELS_MIN = 900  # au moins la moitié de l'hexagone doit être visible (bords, nuages)
ECART_MIN = 0.02  # plancher de l'écart habituel : évite des z-scores énormes
INDICES = ["ndvi", "ndmi"]

DOSSIER_SORTIE = Path("data/processed/zones")
FICHIER_ZONES = DOSSIER_SORTIE / "zones_h3.geojson"
FICHIER_REFERENCE = DOSSIER_SORTIE / "reference_h3.parquet"
FICHIER_NORMALES = DOSSIER_SORTIE / "normales_h3.parquet"
FICHIER_ZSCORES = DOSSIER_SORTIE / "zscores_h3.parquet"


def cellules_h3(x: np.ndarray, y: np.ndarray, resolution: int = RESOLUTION_H3) -> np.ndarray:
    """Identifiant H3 de chaque pixel (tableau y × x), à partir des coordonnées UTM."""
    xx, yy = np.meshgrid(x, y)  # une coordonnée par pixel
    vers_latlon = Transformer.from_crs(CRS_CUBE, CRS_CARTE, always_xy=True)
    lons, lats = vers_latlon.transform(xx.ravel(), yy.ravel())
    ids = [h3.latlng_to_cell(lat, lon, resolution) for lat, lon in zip(lats, lons, strict=True)]
    return np.array(ids).reshape(xx.shape)


def moyennes_par_zone(
    valeurs: np.ndarray, cellules: np.ndarray, pixels_min: int = PIXELS_MIN
) -> pd.Series:
    """Moyenne de l'indice par zone ; NaN si la zone a trop peu de pixels valides."""
    table = pd.DataFrame({"h3": cellules.ravel(), "valeur": valeurs.ravel()})
    groupes = table.groupby("h3")["valeur"]
    return groupes.mean().where(groupes.count() >= pixels_min)  # count() ignore les NaN


def zscore(valeur, moyenne, ecart, ecart_min: float = ECART_MIN):
    """Écart à la normale, en nombre d'écarts habituels."""
    return (valeur - moyenne) / np.maximum(ecart, ecart_min)


def normales(reference: pd.DataFrame) -> pd.DataFrame:
    """Moyenne et écart habituel de chaque indice, par mois et par zone, sur les saisons passées."""
    groupes = reference.groupby(["mois", "h3"])
    resultat = groupes[INDICES].agg(["mean", "std"])
    resultat.columns = [f"{indice}_{stat}" for indice, stat in resultat.columns]
    resultat["nb_saisons"] = groupes["ndvi"].count()
    return resultat.reset_index()


def tableau_par_zone(ds: xr.Dataset, cellules: np.ndarray) -> pd.DataFrame:
    """Une ligne par zone : moyenne du NDVI et du NDMI pour une image."""
    tableau = pd.DataFrame({i: moyennes_par_zone(ds[i].values, cellules) for i in INDICES})
    return tableau.rename_axis("h3").reset_index()


def cellules_pour(ds: xr.Dataset, memoire: dict) -> np.ndarray:
    """Calcule la grille H3 une seule fois par grille de pixels, puis la réutilise."""
    cle = (float(ds["x"][0]), float(ds["y"][0]), ds.sizes["x"], ds.sizes["y"])
    if cle not in memoire:
        memoire[cle] = cellules_h3(ds["x"].values, ds["y"].values)
    return memoire[cle]


def construire_reference(memoire: dict) -> pd.DataFrame:
    morceaux = []
    for fichier in sorted(DOSSIER_HISTORIQUE.glob("*.zarr")):
        ds = xr.open_zarr(fichier).isel(time=0).load()
        date = pd.Timestamp(ds["time"].values)
        tableau = tableau_par_zone(ds, cellules_pour(ds, memoire))
        tableau["annee"], tableau["mois"] = date.year, date.month
        morceaux.append(tableau)
    print(f"Référence : {len(morceaux)} mois passés", flush=True)
    return pd.concat(morceaux, ignore_index=True)


def construire_zscores(memoire: dict, normales_zones: pd.DataFrame) -> pd.DataFrame:
    indices = xr.open_zarr(FICHIER_INDICES)
    morceaux = []
    for i in range(indices.sizes["time"]):
        ds = indices[INDICES].isel(time=i).load()  # une date à la fois : peu de mémoire
        date = pd.Timestamp(ds["time"].values)
        tableau = tableau_par_zone(ds, cellules_pour(ds, memoire))
        tableau["date"], tableau["mois"] = date.normalize(), date.month
        morceaux.append(tableau)
    saison = pd.concat(morceaux, ignore_index=True)
    saison = saison.merge(normales_zones, on=["mois", "h3"], how="left")  # la normale de SON mois
    for indice in INDICES:
        saison[f"z_{indice}"] = zscore(
            saison[indice], saison[f"{indice}_mean"], saison[f"{indice}_std"]
        )
    print(f"Saison : {indices.sizes['time']} dates", flush=True)
    return saison


def ecrire_geojson(cellules: list[str], fichier: Path) -> None:
    """Contour de chaque hexagone, en longitude / latitude (format GeoJSON)."""
    entites = []
    for cellule in sorted(cellules):
        contour = [[lon, lat] for lat, lon in h3.cell_to_boundary(cellule)]
        contour.append(contour[0])  # un polygone GeoJSON se referme sur son premier point
        entites.append(
            {
                "type": "Feature",
                "properties": {"h3": cellule},
                "geometry": {"type": "Polygon", "coordinates": [contour]},
            }
        )
    fichier.write_text(json.dumps({"type": "FeatureCollection", "features": entites}))


def main() -> None:
    DOSSIER_SORTIE.mkdir(parents=True, exist_ok=True)
    memoire = {}

    reference = construire_reference(memoire)
    normales_zones = normales(reference)
    saison = construire_zscores(memoire, normales_zones)

    reference.to_parquet(FICHIER_REFERENCE)
    normales_zones.to_parquet(FICHIER_NORMALES)
    saison.to_parquet(FICHIER_ZSCORES)
    zones = saison.dropna(subset=["z_ndvi"])["h3"].unique().tolist()
    ecrire_geojson(zones, FICHIER_ZONES)

    print(f"Zones H3 retenues : {len(zones)}")
    # contrôle : part des zones nettement sous la normale, mois par mois
    resume = saison.dropna(subset=["z_ndvi"]).groupby("mois")["z_ndvi"]
    controle = pd.DataFrame(
        {
            "z_ndvi_median": resume.median().round(2),
            "part_z_sous_-1.5": resume.apply(lambda z: (z < -1.5).mean()).round(2),
        }
    )
    print(controle.to_string())


if __name__ == "__main__":
    main()
