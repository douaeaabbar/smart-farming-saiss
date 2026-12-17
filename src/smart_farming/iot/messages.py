"""T13b - Format des messages MQTT des capteurs, vérifié avec Pydantic."""

from datetime import datetime

from pydantic import BaseModel, Field

BROKER = "test.mosquitto.org"  # broker public de test ; Mosquitto local (Docker) en semaine 5
PORT = 1883
SUJET_RACINE = "smart-farming-saiss/capteurs"  # préfixe propre au projet : le broker est partagé


class MesureCapteur(BaseModel):
    """Un message de capteur : tout message qui ne respecte pas ce format est rejeté."""

    capteur: str = Field(pattern=r"^C\d{2}$")
    h3: str
    horodatage: datetime
    humidite_sol: float = Field(ge=0, le=100)  # en %
    temperature: float = Field(ge=-20, le=60)  # en °C


def sujet(capteur: str) -> str:
    """Un sujet MQTT par capteur : smart-farming-saiss/capteurs/C01, ..."""
    return f"{SUJET_RACINE}/{capteur}"
