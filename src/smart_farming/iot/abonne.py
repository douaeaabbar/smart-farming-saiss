"""T13b - S'abonne aux capteurs, vérifie chaque message (Pydantic) et l'enregistre.

Lancer depuis la racine du projet, dans un second terminal :
    uv run python -m smart_farming.iot.abonne --duree 120
"""

import argparse
import csv
import time
from pathlib import Path

from paho.mqtt import client as mqtt
from pydantic import ValidationError

from smart_farming.iot.messages import BROKER, PORT, SUJET_RACINE, MesureCapteur

FICHIER_RECUS = Path("data/raw/iot/recus.csv")


def lire_message(charge: bytes) -> MesureCapteur | None:
    """Le message validé, ou None s'il ne respecte pas le format (il est alors rejeté)."""
    try:
        return MesureCapteur.model_validate_json(charge)
    except ValidationError as erreur:
        print(f"Message rejeté : {erreur.errors()[0]['msg']}", flush=True)
        return None


def enregistrer(mesure: MesureCapteur, fichier: Path = FICHIER_RECUS) -> None:
    fichier.parent.mkdir(parents=True, exist_ok=True)
    nouveau = not fichier.exists()
    with fichier.open("a", newline="", encoding="utf-8") as f:
        ecrivain = csv.DictWriter(f, fieldnames=list(MesureCapteur.model_fields))
        if nouveau:
            ecrivain.writeheader()
        ecrivain.writerow(mesure.model_dump(mode="json"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--duree", type=float, default=120, help="secondes d'écoute")
    args = parser.parse_args()

    def a_la_connexion(client, userdata, flags, reason_code, properties):
        client.subscribe(f"{SUJET_RACINE}/#", qos=1)  # # = tous les capteurs
        print(f"Abonnée à {SUJET_RACINE}/# sur {BROKER}", flush=True)

    def a_la_reception(client, userdata, msg):
        mesure = lire_message(msg.payload)
        if mesure is not None:
            enregistrer(mesure)
            print(
                f"{mesure.horodatage:%d/%m %H:%M} {mesure.capteur} : "
                f"sol {mesure.humidite_sol:.1f} %, {mesure.temperature:.1f} °C",
                flush=True,
            )

    client = mqtt.Client(callback_api_version=mqtt.CallbackAPIVersion.VERSION2)
    client.on_connect = a_la_connexion
    client.on_message = a_la_reception
    client.connect(BROKER, PORT)
    client.loop_start()
    time.sleep(args.duree)
    client.loop_stop()
    client.disconnect()


if __name__ == "__main__":
    main()
