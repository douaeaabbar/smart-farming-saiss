import numpy as np
import pytest
from pydantic import ValidationError

from smart_farming.iot.messages import MesureCapteur
from smart_farming.iot.simulateur import en_humidite, placer_capteurs, simuler_reserve


def test_reserve_bornee_par_la_reserve_utile():
    # départ à 30 % de 80 mm = 24 mm ; 100 mm de pluie remplissent le sol (plafond 80)
    reserve = simuler_reserve([100, 0, 0], [0, 5, 5], [1, 1, 1], reserve_utile=80, irrigue=False)
    assert reserve.tolist() == pytest.approx([80, 76, 72])  # Kc de janvier = 0,8


def test_irrigation_au_printemps():
    # avril, 10 mm d'ET0 : 30 - 10 = 20 mm, sous le seuil de 40 mm -> + 25 mm d'arrosage
    assert simuler_reserve([0], [10], [4], 100, irrigue=True)[0] == pytest.approx(45)
    assert simuler_reserve([0], [10], [4], 100, irrigue=False)[0] == pytest.approx(20)


def test_humidite_entre_fletrissement_et_capacite():
    assert en_humidite(0, 80) == pytest.approx(12)
    assert en_humidite(80, 80) == pytest.approx(32)


def test_placer_capteurs_reproductible_et_sans_doublon():
    zones = [f"z{i}" for i in range(50)]
    a, b = placer_capteurs(zones), placer_capteurs(zones)
    assert a.equals(b) and a["h3"].is_unique and len(a) == 12


def test_message_invalide_rejete():
    valide = {
        "capteur": "C01",
        "h3": "x",
        "horodatage": "2025-11-15T10:00:00",
        "humidite_sol": 18.5,
        "temperature": 21.0,
    }
    assert MesureCapteur(**valide).humidite_sol == 18.5
    with pytest.raises(ValidationError):
        MesureCapteur(**{**valide, "humidite_sol": 150})  # humidité impossible
    assert np.isfinite(MesureCapteur(**valide).temperature)
