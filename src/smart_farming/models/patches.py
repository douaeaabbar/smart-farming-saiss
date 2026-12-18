"""T9a - Patches Sentinel-2 et masques d'anomalies (pseudo-étiquettes) pour entraîner un U-Net.

Lancer depuis la racine du projet :
    uv run python -m smart_farming.models.patches
"""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from smart_farming.ingestion.historique import DOSSIER_SORTIE as DOSSIER_HISTORIQUE
from smart_farming.ingestion.sentinel import CLASSES_CLAIRES, FICHIER_CUBE
from smart_farming.processing.indices import FICHIER_INDICES, en_reflectance

BANDES = ["B04", "B05", "B08", "B8A", "B11"]  # 5 bandes + 2 canaux de saison = 7 canaux
TAILLE = 128  # côté d'un patch, en pixels de 20 m (2,56 km)
SEUIL_Z = -1.5  # un pixel est anormal si son NDVI est 1,5 écart habituel sous sa normale
ECART_MIN = 0.02  # même plancher qu'en T10
IGNORE = 255  # pixel sans étiquette (nuage, pas de normale) : exclu de l'apprentissage
PART_IGNORE_MAX = 0.5  # un patch à moitié nuageux est écarté
FICHIER_PATCHES = Path("data/processed/patches/patches_t9.npz")


def normales_pixel(grille: xr.DataArray) -> xr.Dataset:
    """Moyenne et écart habituel du NDVI de chaque pixel, mois par mois, sur les 5 saisons."""
    mois = [xr.open_zarr(f)["ndvi"].load() for f in sorted(DOSSIER_HISTORIQUE.glob("*.zarr"))]
    ndvi = xr.concat(mois, dim="time").reindex_like(grille, method="nearest", tolerance=10)
    groupes = ndvi.groupby("time.month")
    return xr.Dataset({"moyenne": groupes.mean("time"), "ecart": groupes.std("time", ddof=1)})


def masque_anomalie(z: np.ndarray, seuil: float = SEUIL_Z) -> np.ndarray:
    """1 = anomalie, 0 = normal, 255 = pas d'étiquette (z inconnu)."""
    masque = np.where(z <= seuil, 1, 0).astype(np.uint8)
    masque[np.isnan(z)] = IGNORE
    return masque


def decouper(tableau: np.ndarray, taille: int = TAILLE) -> list[tuple[int, int, np.ndarray]]:
    """Découpe (..., H, W) en carrés sans chevauchement ; les bords incomplets sont laissés."""
    h, w = tableau.shape[-2:]
    return [
        (i, j, tableau[..., i * taille : (i + 1) * taille, j * taille : (j + 1) * taille])
        for i in range(h // taille)
        for j in range(w // taille)
    ]


def ensemble_selon_colonne(j: int, nb_colonnes: int) -> str:
    """Séparation SPATIALE : ouest = train, puis val, est = test (jamais le même champ)."""
    position = j / nb_colonnes
    if position < 0.6:
        return "train"
    return "val" if position < 0.75 else "test"


def canaux_saison(date: pd.Timestamp, forme: tuple[int, int]) -> np.ndarray:
    """Deux canaux constants (sinus, cosinus du jour de l'année) : le modèle sait quand on est."""
    angle = 2 * np.pi * date.dayofyear / 365.25
    return np.stack([np.full(forme, np.sin(angle)), np.full(forme, np.cos(angle))])


def main() -> None:
    cube = xr.open_zarr(FICHIER_CUBE)
    indices = xr.open_zarr(FICHIER_INDICES)
    normales = normales_pixel(indices["ndvi"].isel(time=0)).load()

    X, Y, meta = [], [], []
    for t in range(indices.sizes["time"]):
        date = pd.Timestamp(indices["time"].values[t])
        ndvi = indices["ndvi"].isel(time=t).load()
        normale = normales.sel(month=date.month)
        z = ((ndvi - normale["moyenne"]) / np.maximum(normale["ecart"], ECART_MIN)).values
        masque = masque_anomalie(z)

        image = cube.isel(time=t).load()
        clair = image["SCL"].isin(CLASSES_CLAIRES)
        bandes = np.stack([en_reflectance(image[b]).where(clair).values for b in BANDES])
        bandes = np.nan_to_num(bandes, nan=0.0)  # nuages : 0 (et étiquette 255)
        entree = np.concatenate([bandes, canaux_saison(date, bandes.shape[1:])])
        entree = entree.astype(np.float16)  # deux fois moins de place, assez précis

        nb_colonnes = entree.shape[-1] // TAILLE
        for (i, j, x), (_, _, y) in zip(decouper(entree), decouper(masque), strict=True):
            if (y == IGNORE).mean() > PART_IGNORE_MAX:
                continue
            X.append(x)
            Y.append(y)
            meta.append((date.strftime("%Y-%m-%d"), i, j, ensemble_selon_colonne(j, nb_colonnes)))
        print(f"{date:%Y-%m-%d} : {len(X)} patches au total", flush=True)

    dates, lignes, colonnes, ensembles = (np.array(v) for v in zip(*meta, strict=True))
    FICHIER_PATCHES.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        FICHIER_PATCHES,
        X=np.stack(X),
        Y=np.stack(Y),
        date=dates,
        ligne=lignes,
        colonne=colonnes,
        ensemble=ensembles,
    )
    Y = np.stack(Y)
    for nom in ["train", "val", "test"]:
        y = Y[ensembles == nom]
        part = (y == 1).sum() / max((y != IGNORE).sum(), 1)
        print(f"{nom} : {len(y)} patches, {part:.1%} de pixels anormaux")


if __name__ == "__main__":
    main()
