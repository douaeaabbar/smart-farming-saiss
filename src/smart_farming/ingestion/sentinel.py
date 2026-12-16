"""Ticket T3 — télécharge les images Sentinel-2 L2A de la saison sur l'AOI du Saïss.

Lancer depuis la racine du projet :
    uv run python -m smart_farming.ingestion.sentinel
"""

from pathlib import Path

import odc.stac
import planetary_computer
import xarray as xr
from pystac_client import Client

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
# (lon min, lat min, lon max, lat max), voir config/aoi.geojson
BBOX_AOI = (-5.32, 33.84, -5.10, 34.02)
PERIODE = "2025-10-01/2026-06-30"
NUAGES_MAX_TUILE = 30  # % de nuages sur la tuile entière (premier filtre, grossier)

BANDES = ["B04", "B05", "B08", "B8A", "B11"]
RESOLUTION = 20  # mètres (résolution d'origine de la SCL, de B5, B8A et B11)
CRS = "EPSG:32630"  # UTM zone 30 Nord : coordonnées en mètres
DECOUPAGE = {"time": 1, "x": 512, "y": 512}  # taille des morceaux traités par dask

CLASSES_CLAIRES = [2, 4, 5, 6, 7]  # zones sombres, végétation, sol nu, eau, non classé
SEUIL_CLAIR = 0.6  # on garde une date si au moins 60 % de l'AOI est clair
NB_DATES_MIN = 10  # critère d'acceptation AC-01
TAILLE_LOT = 6  # dates par lot ; chaque lot redemande des liens signés neufs

DOSSIER_SORTIE = Path("data/raw/sentinel2")
FICHIER_CUBE = DOSSIER_SORTIE / "saiss_2025-10_2026-06.zarr"
FICHIER_RAPPORT = DOSSIER_SORTIE / "rapport_dates.csv"


def chercher_images(periode: str = PERIODE, nuages_max: int = NUAGES_MAX_TUILE):
    """Cherche les images Sentinel-2 L2A de la période qui touchent l'AOI."""
    catalogue = Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)
    recherche = catalogue.search(
        collections=["sentinel-2-l2a"],
        bbox=BBOX_AOI,
        datetime=periode,
        query={"eo:cloud_cover": {"lt": nuages_max}},
    )
    return recherche.item_collection()


def charger(images, bandes: list[str]) -> xr.Dataset:
    """Prépare le cube des bandes demandées, découpé sur l'AOI (sans encore télécharger)."""
    return odc.stac.load(
        images,
        bands=bandes,
        bbox=BBOX_AOI,
        crs=CRS,
        resolution=RESOLUTION,
        groupby="solar_day",  # fusionne les morceaux d'une même date de passage
        chunks=DECOUPAGE,  # mode paresseux : rien n'est téléchargé avant le calcul
    )


def fraction_claire(cube: xr.Dataset) -> xr.DataArray:
    """Renvoie, pour chaque date, la part (entre 0 et 1) des pixels de la SCL qui sont clairs."""
    scl = cube["SCL"]
    nb_pixels_clairs = scl.isin(CLASSES_CLAIRES).sum(dim=["y", "x"])
    nb_pixels_total = scl.notnull().sum(dim=["y", "x"])
    fractions = nb_pixels_clairs / nb_pixels_total
    return fractions.compute()  # lance vraiment le calcul (dask est paresseux)


def telecharger_cube(indices: list[int]) -> None:
    """Écrit le cube par lots, avec des liens signés neufs pour chaque lot."""
    nb_lots = (len(indices) + TAILLE_LOT - 1) // TAILLE_LOT
    for debut in range(0, len(indices), TAILLE_LOT):
        lot = indices[debut : debut + TAILLE_LOT]
        images = chercher_images()  # nouvelle recherche = nouveaux liens signés
        cube = charger(images, BANDES + ["SCL"]).isel(time=lot)
        if debut == 0:
            cube.to_zarr(FICHIER_CUBE, mode="w")  # le premier lot crée le fichier
        else:
            cube.to_zarr(FICHIER_CUBE, mode="a", append_dim="time")  # les autres s'ajoutent
        print(f"Lot {debut // TAILLE_LOT + 1}/{nb_lots} écrit ({len(lot)} dates)")


def main() -> None:
    images = chercher_images()
    print(f"{len(images)} images trouvées sur la saison")
    if not images:
        raise RuntimeError("Aucune image Sentinel-2 trouvée sur la période.")

    # Temps 1 : seulement la SCL, pour mesurer les nuages sur l'AOI
    scl = charger(images, ["SCL"])
    fractions = fraction_claire(scl)
    garder = fractions >= SEUIL_CLAIR
    nb_dates = int(garder.sum().item())

    # Rapport de toutes les dates : écrit AVANT le contrôle, pour l'avoir même en cas d'échec
    DOSSIER_SORTIE.mkdir(parents=True, exist_ok=True)
    rapport = fractions.to_dataframe(name="fraction_claire")[["fraction_claire"]]
    rapport["gardee"] = garder.values
    rapport.to_csv(FICHIER_RAPPORT)

    print(
        f"{nb_dates} dates sur {fractions.sizes['time']} "
        f"ont au moins {SEUIL_CLAIR:.0%} de pixels clairs"
    )

    # Critère d'acceptation AC-01
    if nb_dates < NB_DATES_MIN:
        raise RuntimeError(f"AC-01 non respecté : seulement {nb_dates} dates claires.")

    # Temps 2 : les 5 bandes + la SCL, par lots, seulement pour les dates gardées
    indices = [i for i, garde in enumerate(garder.values) if garde]
    print("Téléchargement et écriture du cube, par lots…")
    telecharger_cube(indices)
    print(f"Cube enregistré : {FICHIER_CUBE}")


if __name__ == "__main__":
    main()
