"""T6 - Fonctions pour afficher les indices sur une carte web."""

import matplotlib
import numpy as np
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
