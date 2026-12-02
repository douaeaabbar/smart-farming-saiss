"""Ticket T2 — vérifie que chaque source de données du projet est accessible."""

import json  # pour lire et écrire du JSON. On s'en sert pour lire aoi.geojson
import socket  # permet de vérifier la connectivité réseau et de gérer les erreurs liées aux connexions réseau
from pathlib import Path  # un objet qui représente un chemin de fichier

import httpx  # lire et envoyer des données sur le web

AOI_PATH = Path(
    "config/aoi.geojson"
)  # constante représentant le chemin vers le fichier GeoJSON contenant la géométrie de la zone d'étude
CENTRE = {
    "latitude": 33.93,
    "longitude": -5.21,
}  # centre de l'AOI : Area of Intrest la zone géographique précise que le projet surveille
TIMEOUT = 30  # secondes Si un serveur ne répond pas en 30 secondes, on abandonne
MQTT_HOST = "test.mosquitto.org"  # adresse du broker.
MQTT_PORT = 1883  # représente son port


# charger la géométrie d'une zone d'étude (AOI) depuis un fichier GeoJSON et de la retourner sous forme de dictionnaire Python.


def charger_aoi() -> dict:
    """Lit la géométrie de la zone d'étude."""
    data = json.loads(
        AOI_PATH.read_text(encoding="utf-8")
    )  # lit le contenu du fichier GeoJSON sous forme de texte.
    return data["features"][0][
        "geometry"
    ]  # transforme ce texte JSON en objet Python (dictionnaire) et stocke le dans var data


# rechercher les images satellites Sentinel-2 L2A qui couvrent ta zone d'étude (AOI), prises entre deux dates et ayant moins de 30 % de couverture nuageuse


def verifier_sentinel2() -> str:
    """Cherche les images Sentinel-2 L2A de la zone, avec moins de 30 % de nuages."""
    import planetary_computer  # interagir avec Microsoft Planetary Computer et de signer les liens d'accès aux données.
    from pystac_client import (
        Client,  # permet de se connecter avec un catalogue STAC (SpatioTemporal Asset Catalog) et de rechercher des images satellites.
    )

    # STAC signifie SpatioTemporal Asset Catalog. C'est un standard qui organise les données géospatiales selon leur localisation, leur date et leurs caractéristiques

    catalogue = Client.open(  # se connecte au catalogue STAC
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,  # signe automatiquement les liens des ressources pour permettre l'accès aux données protégées par des URL temporaires
    )
    recherche = catalogue.search(
        collections=["sentinel-2-l2a"],  # Type de données recherchées : Sentinel-2 L2A
        intersects=charger_aoi(),  # Recherche les images qui intersectent ta zone AOI
        datetime="2025-10-01/2026-06-30",  # Recherche les images prises entre le 1er octobre 2025 et le 30 juin 2026
        query={
            "eo:cloud_cover": {"lt": 30}
        },  # Recherche les images ayant moins de 30 % de couverture nuageuse
    )

    images = list(recherche.items())  # récupère les éléments correspondant aux critères de recherch
    if not images:  #
        raise RuntimeError(
            "aucune image trouvée"
        )  # Si aucune image n'est trouvée, le programme déclenche une erreur. Si des images existent, il continue l'exécution.
    return f"{len(images)} images, ex. {images[0].id}"


# récupérer les données météorologiques historiques sur une période de 7 jours pour le centre de la zone d'étude, en utilisant l'API Open-Meteo.


def verifier_open_meteo() -> str:
    """Demande 7 jours de météo passée au centre de la zone."""

    params = {
        **CENTRE,  # opération unpacking: Ajoute les coordonnées géographiques du centre de la zone
        "start_date": "2026-03-01",
        "end_date": "2026-03-07",
        "daily": "precipitation_sum,et0_fao_evapotranspiration",  # récupère Les précipitations (quantité de pluie). L'évapotranspiration de référence (ET₀)quantité d'eau perdue par évaporation et transpiration
        "timezone": "Africa/Casablanca",
    }
    reponse = httpx.get(
        "https://archive-api.open-meteo.com/v1/archive", params=params, timeout=TIMEOUT
    )  # bibliothèque httpx pour envoyer une requête GET à Open-Meteo
    reponse.raise_for_status()  # lève une erreur si le code HTTP n'est pas 2xx
    jours = reponse.json()["daily"]["time"]
    return f"{len(jours)} jours reçus"  # compte le nombre de dates reçues


def verifier_plantvillage() -> str:
    """Vérifie que les 21 classes des cultures du Saïss existent dans PlantVillage."""
    url = "https://api.github.com/repos/spMohanty/PlantVillage-Dataset/contents/raw/color"
    cultures = (
        "Apple___",
        "Grape___",
        "Potato___",
        "Tomato___",
    )  # pommier, vigne, pomme de terre, tomate

    reponse = httpx.get(url, timeout=TIMEOUT)
    reponse.raise_for_status()

    elements = reponse.json()  # une LISTE de dictionnaires, un par dossier (= une classe)

    # 1. Garder le "name" des éléments dont le nom commence par l'une de nos cultures
    classes = [element["name"] for element in elements if element["name"].startswith(cultures)]

    # 2. Vérifier qu'il y en a exactement 21
    if len(classes) != 21:
        raise RuntimeError(f"21 classes attendues, {len(classes)} trouvées")

    # 3. Renvoyer le message de succès
    return f"{len(classes)} classes du Saïss trouvées"


def verifier_plantdoc() -> str:
    """Compte les classes (dossiers) du jeu PlantDoc sur GitHub."""
    url = "https://api.github.com/repos/pratikkayal/PlantDoc-Dataset/contents/train"

    reponse = httpx.get(url, timeout=TIMEOUT)
    reponse.raise_for_status()

    elements = reponse.json()  # une LISTE de dictionnaires, un par fichier ou dossier

    # 1. Garder le "name" des éléments dont le "type" vaut "dir"
    classes = [element["name"] for element in elements if element["type"] == "dir"]

    # 2. Si la liste est vide, lever une erreur
    if not classes:
        raise RuntimeError("Aucune classe trouvée dans le dataset PlantDoc")

    # 3. Renvoyer le nombre de classes
    return f"{len(classes)} classes trouvées"


# cette fonction vérifie que le stockage AWS répond et qu'il contient des fichiers correspondant au chemin recherché. Elle ne télécharge pas les images.


def verifier_agriculture_vision() -> str:
    """Vérifie l'accès au dataset Agriculture-Vision sur AWS."""

    url = "https://intelinair-data-releases.s3.us-east-1.amazonaws.com/"  # adresse du bucket S3 d'Amazon Web Services (AWS) où le dataset Agriculture-Vision est stocké. Le bucket est un conteneur de stockage pour les fichiers et les données sur AWS.
    # bucket est un espace de stockage dans lequel on peut conserver des fichiers : images, vidéos, documents
    params = {
        "list-type": "2",  # demande à AWS d'utiliser la version 2 de son système de liste des objets.
        "prefix": "agriculture-vision/cvpr_paper_2020/",  # indique le chemin des fichiers qu'on souhaite consulter dans le bucket.
    }

    reponse = httpx.get(url, params=params, timeout=TIMEOUT)
    reponse.raise_for_status()

    if (
        "<Key>" not in reponse.text
    ):  # AWS retourne ici une réponse XML.si <Key> existe, on a détecté au moins un fichier. sinon erreur
        raise RuntimeError("aucun fichier trouvé dans le bucket")

    return "bucket AWS accessible, fichiers détectés"


# vérifie que le broker MQTT est joignable sur le réseau.
# MQTT servira à transmettre les données des capteurs IoT simulés.
# Publisher : envoie les données (par exemple, humidité du sol).
# Broker : reçoit et distribue les messages.
# Subscriber : reçoit les messages auxquels il s'est abonné.
def verifier_mqtt() -> str:
    """Vérifie que le broker MQTT est joignable."""

    with socket.create_connection((MQTT_HOST, MQTT_PORT), timeout=TIMEOUT):
        return f"broker accessible sur {MQTT_HOST}:{MQTT_PORT}"  #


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
