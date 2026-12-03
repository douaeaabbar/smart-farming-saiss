"""Ticket T4 — calcule NDVI, NDMI et NDRE sur le cube Sentinel-2 de la saison.

Lancer depuis la racine du projet :
    uv run python -m smart_farming.processing.indices
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # dessine dans des fichiers, sans ouvrir de fenêtre
import matplotlib.pyplot as plt  # noqa: E402
import xarray as xr  # noqa: E402

from smart_farming.ingestion.sentinel import CLASSES_CLAIRES, FICHIER_CUBE  # noqa: E402

DECALAGE = 1000  # ajouté par l'ESA depuis la version de traitement 04.00 (2022)
ECHELLE = 10_000  # les réflectances sont stockées multipliées par 10 000

DOSSIER_SORTIE = Path("data/processed/indices")
FICHIER_INDICES = DOSSIER_SORTIE / "indices_saiss.zarr"
DOSSIER_RAPPORT = Path("reports")
FICHIER_SERIES = DOSSIER_RAPPORT / "series_indices.csv"
FIGURE_SERIES = DOSSIER_RAPPORT / "figures" / "series_indices.png"
FIGURE_CARTE = DOSSIER_RAPPORT / "figures" / "carte_ndvi.png"


# convertit les valeurs brutes de Sentinel-2 en réflectance
def en_reflectance(bande: xr.DataArray) -> xr.DataArray:
    """Convertit les valeurs brutes en réflectance ; les valeurs impossibles deviennent NaN."""
    reflectance = (bande - DECALAGE) / ECHELLE
    return reflectance.where(
        (reflectance > 0) & (reflectance <= 1)
    )  # garde la réflectance si >0 et <= à 1 or case vide


def indice_normalise(a: xr.DataArray, b: xr.DataArray) -> xr.DataArray:
    """Formule commune aux trois indices : (a - b) / (a + b)."""
    return (a - b) / (a + b)


def calculer_indices(cube: xr.Dataset) -> xr.Dataset:
    """Masque les nuages, convertit en réflectance et calcule NDVI, NDMI et NDRE."""
    clair = cube["SCL"].isin(CLASSES_CLAIRES)
    r = {b: en_reflectance(cube[b]).where(clair) for b in ["B04", "B05", "B08", "B8A", "B11"]}
    return xr.Dataset(
        {
            "ndvi": indice_normalise(r["B08"], r["B04"]),  # vigueur
            "ndmi": indice_normalise(r["B08"], r["B11"]),  # eau dans les feuilles
            "ndre": indice_normalise(r["B8A"], r["B05"]),  # azote, red-edge
        }
    )


def tracer_series(series) -> None:
    """Courbes de la moyenne des trois indices sur l'AOI, date par date."""
    fig, ax = plt.subplots(figsize=(10, 5))
    for nom in ["ndvi", "ndmi", "ndre"]:
        ax.plot(series.index, series[nom], marker="o", label=nom.upper())
    ax.set_title("Indices moyens sur l'AOI du Saïss, saison 2025-2026")
    ax.set_ylabel("Valeur de l'indice")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.autofmt_xdate()
    fig.savefig(FIGURE_SERIES, dpi=150, bbox_inches="tight")
    plt.close(fig)


def tracer_carte(indices: xr.Dataset, date) -> None:
    """Carte du NDVI à une date donnée."""
    fig, ax = plt.subplots(figsize=(8, 8))
    indices["ndvi"].sel(time=date).plot(ax=ax, cmap="RdYlGn", vmin=-0.1, vmax=0.9)
    ax.set_title(f"NDVI — AOI du Saïss — {str(date)[:10]}")
    ax.set_aspect("equal")
    fig.savefig(FIGURE_CARTE, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cube = xr.open_zarr(FICHIER_CUBE)
    indices = calculer_indices(cube)

    DOSSIER_SORTIE.mkdir(parents=True, exist_ok=True)
    print("Calcul et écriture des indices…")
    indices.to_zarr(FICHIER_INDICES, mode="w")
    indices = xr.open_zarr(FICHIER_INDICES)  # on relit le résultat : pas de second calcul

    # Moyenne de chaque indice sur toute l'AOI, pour chaque date
    series = indices.mean(dim=["y", "x"]).compute().to_dataframe()[["ndvi", "ndmi", "ndre"]]
    (DOSSIER_RAPPORT / "figures").mkdir(parents=True, exist_ok=True)
    series.to_csv(FICHIER_SERIES)
    tracer_series(series)

    # Carte à la date où la végétation est la plus vigoureuse en moyenne
    date_pic = series["ndvi"].idxmax()
    tracer_carte(indices, date_pic)

    print(f"Indices enregistrés : {FICHIER_INDICES}")
    print(f"NDVI moyen : min {series['ndvi'].min():.2f}, max {series['ndvi'].max():.2f}")
    print(f"Pic de végétation : {str(date_pic)[:10]}")


if __name__ == "__main__":
    main()
