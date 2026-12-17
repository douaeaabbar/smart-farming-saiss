"""T13b - Publie sur MQTT les mesures d'une journée simulée, heure par heure (horloge simulée).

Lancer depuis la racine du projet (2 secondes réelles = 1 heure simulée) :
    uv run python -m smart_farming.iot.publieur --date 2025-11-15 --intervalle 2
"""

import argparse
import time

import pandas as pd
from paho.mqtt import client as mqtt

from smart_farming.iot.messages import BROKER, PORT, MesureCapteur, sujet
from smart_farming.iot.simulateur import FICHIER_HORAIRE


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="2025-11-15", help="journée simulée à rejouer")
    parser.add_argument("--intervalle", type=float, default=2.0, help="secondes par heure simulée")
    args = parser.parse_args()

    mesures = pd.read_parquet(FICHIER_HORAIRE)
    jour = mesures[mesures["horodatage"].dt.normalize() == pd.Timestamp(args.date)]
    if jour.empty:
        raise SystemExit(f"Aucune mesure simulée le {args.date}")

    client = mqtt.Client(callback_api_version=mqtt.CallbackAPIVersion.VERSION2)
    client.connect(BROKER, PORT)
    client.loop_start()  # le réseau est géré en arrière-plan
    for heure, groupe in jour.groupby("horodatage"):
        for ligne in groupe.itertuples():
            message = MesureCapteur(
                capteur=ligne.capteur,
                h3=ligne.h3,
                horodatage=ligne.horodatage,
                humidite_sol=ligne.humidite_sol,
                temperature=ligne.temperature,
            )
            client.publish(sujet(message.capteur), message.model_dump_json(), qos=1)
        print(f"{heure:%Y-%m-%d %H:%M} : {len(groupe)} mesures publiées", flush=True)
        time.sleep(args.intervalle)
    client.loop_stop()
    client.disconnect()


if __name__ == "__main__":
    main()
