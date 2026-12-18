"""T6 et T16 - Fonctions pour afficher les indices et les zones à risque sur une carte web."""

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from pyproj import Transformer

RESOLUTION = 20  # mètres par pixel
CRS_CUBE = "EPSG:32630"  # UTM zone 30 Nord, en mètres
CRS_CARTE = "EPSG:4326"  # latitude / longitude

# bornes de couleur de chaque indice : rouge en bas, vert en haut
ECHELLES = {"ndvi": (-0.1, 0.9), "ndmi": (-0.4, 0.4), "ndre": (-0.1, 0.6)}

DESCRIPTIONS = {
    "ndvi": (
        "Vigueur de la végétation : vert = plantes vigoureuses, rouge = sol nu ou plantes faibles."
    ),
    "ndmi": "Eau dans les feuilles : vert = bien hydratées, rouge = stress hydrique.",
    "ndre": "Chlorophylle et azote : repère une carence plus tôt que le NDVI.",
}


def en_image_coloree(valeurs: np.ndarray, indice: str) -> np.ndarray:
    """Transforme un tableau d'indice en image RGBA ; les NaN (nuages) deviennent transparents."""
    vmin, vmax = ECHELLES[indice]
    palette = matplotlib.colormaps["RdYlGn"]
    image = palette(Normalize(vmin, vmax)(valeurs))  # valeurs -> couleurs entre 0 et 1
    image[np.isnan(valeurs), 3] = 0  # 4e canal = transparence
    return (image * 255).astype(np.uint8)


def limites_wgs84(x: np.ndarray, y: np.ndarray) -> list[list[float]]:
    """Coins de la zone [[sud, ouest], [nord, est]] en latitude / longitude."""
    demi = RESOLUTION / 2  # x et y sont les centres des pixels : on ajoute un demi-pixel
    xmin, xmax = x.min() - demi, x.max() + demi
    ymin, ymax = y.min() - demi, y.max() + demi
    vers_latlon = Transformer.from_crs(CRS_CUBE, CRS_CARTE, always_xy=True)
    lons, lats = vers_latlon.transform([xmin, xmin, xmax, xmax], [ymin, ymax, ymin, ymax])
    return [[min(lats), min(lons)], [max(lats), max(lons)]]


# --- T16 : zones à risque ---
NOMS_NIVEAU = {0: "vert", 1: "orange", 2: "rouge"}
COULEURS_NIVEAU = {0: "#1a9850", 1: "#fd8d3c", 2: "#d73027"}
COULEUR_SANS_IMAGE = "#bdbdbd"  # zone cachée par les nuages ce jour-là


def geojson_risque(zones: dict, scores: pd.DataFrame) -> dict:
    """Ajoute à chaque hexagone son score, son niveau confirmé, sa cause et sa couleur."""
    par_zone = scores.set_index("h3")
    entites = []
    for entite in zones["features"]:
        h3_id = entite["properties"]["h3"]
        ligne = par_zone.loc[h3_id] if h3_id in par_zone.index else None
        if ligne is None or pd.isna(ligne["niveau_confirme"]):
            proprietes = {"score": "-", "niveau": "sans image", "cause": "-"}
            couleur = COULEUR_SANS_IMAGE
        else:
            niveau = int(ligne["niveau_confirme"])
            proprietes = {
                "score": f"{ligne['score']:.0f}",
                "niveau": NOMS_NIVEAU[niveau],
                "cause": ligne["cause"],
            }
            couleur = COULEURS_NIVEAU[niveau]
        entites.append({**entite, "properties": {"h3": h3_id, **proprietes, "couleur": couleur}})
    return {"type": "FeatureCollection", "features": entites}
