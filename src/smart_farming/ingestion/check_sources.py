"""Ticket T2 — vérifie que chaque source de données du projet est accessible.

Lancer depuis la racine du projet :
    uv run python -m smart_farming.ingestion.check_sources
"""

import json
import socket
from pathlib import Path

import httpx

AOI_PATH = Path("config/aoi.geojson")
CENTRE = {"latitude": 33.93, "longitude": -5.21}  # centre de l'AOI (Saïss, Aïn Taoujdate)
TIMEOUT = 30  # secondes

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
PLANTVILLAGE_URL = "https://api.github.com/repos/spMohanty/PlantVillage-Dataset/contents/raw/color"
PLANTDOC_URL = "https://api.github.com/repos/pratikkayal/PlantDoc-Dataset/contents/train"
AGRI_VISION_URL = "https://intelinair-data-releases.s3.us-east-1.amazonaws.com/"

# Broker public de test ; remplacé par Mosquitto en local (Docker) en semaine 4.
MQTT_HOST = "test.mosquitto.org"
MQTT_PORT = 1883

CULTURES_SAISS = ("Apple___", "Grape___", "Potato___", "Tomato___")
NB_CLASSES_ATTENDU = 21  # décidé dans la spécification


def charger_aoi() -> dict:
    """Lit la géométrie de la zone d'étude depuis le fichier GeoJSON."""
    data = json.loads(AOI_PATH.read_text(encoding="utf-8"))
    return data["features"][0]["geometry"]


def verifier_sentinel2() -> str:
    """Cherche les images Sentinel-2 L2A de la saison sur l'AOI, avec moins de 30 % de nuages."""
    # Imports locaux : si l'une de ces librairies manque, seule cette vérification échoue.
    import planetary_computer
    from pystac_client import Client

    # sign_inplace signe les liens : sans signature, Planetary Computer refuse l'accès.
    catalogue = Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)
    recherche = catalogue.search(
        collections=["sentinel-2-l2a"],
        intersects=charger_aoi(),
        datetime="2025-10-01/2026-06-30",
        query={"eo:cloud_cover": {"lt": 30}},
    )
    images = list(recherche.items())
    if not images:
        raise RuntimeError("aucune image trouvée")
    return f"{len(images)} images, ex. {images[0].id}"


def verifier_open_meteo() -> str:
    """Demande 7 jours de météo passée (pluie, ET0) au centre de l'AOI."""
    params = {
        **CENTRE,
        "start_date": "2026-03-01",
        "end_date": "2026-03-07",
        "daily": "precipitation_sum,et0_fao_evapotranspiration",
        "timezone": "Africa/Casablanca",
    }
    reponse = httpx.get(OPEN_METEO_URL, params=params, timeout=TIMEOUT)
    reponse.raise_for_status()
    jours = reponse.json()["daily"]["time"]
    return f"{len(jours)} jours reçus"


def verifier_plantvillage() -> str:
    """Vérifie que les 21 classes des cultures du Saïss existent dans PlantVillage."""
    reponse = httpx.get(PLANTVILLAGE_URL, timeout=TIMEOUT)
    reponse.raise_for_status()

    elements = reponse.json()  # un dossier par classe
    classes = [e["name"] for e in elements if e["name"].startswith(CULTURES_SAISS)]

    if len(classes) != NB_CLASSES_ATTENDU:
        raise RuntimeError(f"{NB_CLASSES_ATTENDU} classes attendues, {len(classes)} trouvées")
    return f"{len(classes)} classes du Saïss trouvées"


def verifier_plantdoc() -> str:
    """Compte les classes (dossiers) du jeu PlantDoc sur GitHub."""
    reponse = httpx.get(PLANTDOC_URL, timeout=TIMEOUT)
    reponse.raise_for_status()

    elements = reponse.json()
    classes = [e["name"] for e in elements if e["type"] == "dir"]

    if not classes:
        raise RuntimeError("aucune classe trouvée dans PlantDoc")
    return f"{len(classes)} classes trouvées"


def verifier_agriculture_vision() -> str:
    """Vérifie que le bucket S3 public d'Agriculture-Vision répond (sans rien télécharger)."""
    params = {
        "list-type": "2",
        "prefix": "agriculture-vision/cvpr_paper_2020/",
        "max-keys": "5",  # 5 noms de fichiers suffisent pour prouver l'accès
    }
    reponse = httpx.get(AGRI_VISION_URL, params=params, timeout=TIMEOUT)
    reponse.raise_for_status()

    # La réponse S3 est en XML : chaque fichier apparaît dans une balise <Key>.
    nb_fichiers = reponse.text.count("<Key>")
    if nb_fichiers == 0:
        raise RuntimeError("aucun fichier trouvé dans le bucket")
    return f"bucket accessible, {nb_fichiers} fichiers listés"


def verifier_mqtt() -> str:
    """Vérifie que le broker MQTT accepte une connexion réseau."""
    with socket.create_connection((MQTT_HOST, MQTT_PORT), timeout=TIMEOUT):
        return f"broker accessible sur {MQTT_HOST}:{MQTT_PORT}"


VERIFICATIONS = {
    "Sentinel-2": verifier_sentinel2,
    "Open-Meteo": verifier_open_meteo,
    "PlantVillage": verifier_plantvillage,
    "PlantDoc": verifier_plantdoc,
    "Agriculture-Vision": verifier_agriculture_vision,
    "MQTT": verifier_mqtt,
}


def main() -> None:
    echecs = 0
    for nom, fonction in VERIFICATIONS.items():
        try:
            print(f"[OK]    {nom:<20} {fonction()}")
        except Exception as erreur:  # on veut voir toutes les sources, même si l'une échoue
            echecs += 1
            print(f"[ÉCHEC] {nom:<20} {type(erreur).__name__}: {erreur}")
    print(f"\n{len(VERIFICATIONS) - echecs}/{len(VERIFICATIONS)} sources accessibles")


if __name__ == "__main__":
    main()
