import numpy as np
import pandas as pd
import pytest

from smart_farming.risk.score import (
    combiner_meteo_sol,
    niveau,
    niveau_confirme,
    note_depuis_z,
    score_risque,
)


def test_note_depuis_z():
    notes = note_depuis_z([-3, 0, 1.5, -1.5, -6])
    assert notes.tolist() == pytest.approx([1, 0, 0, 0.5, 1])  # au-dessus de la normale : 0


def test_score_risque_ignore_les_notes_absentes():
    notes = pd.DataFrame({"vigueur": [1.0], "eau": [1.0], "meteo": [0.0], "ia": [np.nan]})
    # (0,30 + 0,30) / (0,30 + 0,30 + 0,25) = 70,6 : l'IA absente ne compte pas
    assert score_risque(notes)[0] == pytest.approx(100 * 0.6 / 0.85)


def test_niveau_seuils():
    assert niveau(pd.Series([39.9, 40, 69.9, 70, np.nan])).tolist()[:4] == [0, 1, 1, 2]


def test_niveau_confirme_sur_deux_dates():
    niveaux = pd.Series([2, 2, 0, 1, np.nan, 1])  # vide = date nuageuse
    attendu = [0, 2, 0, 0, np.nan, 1]
    assert niveau_confirme(niveaux).tolist() == pytest.approx(attendu, nan_ok=True)


def test_combiner_meteo_sol():
    combine = combiner_meteo_sol([0.8, 0.8], [0.2, np.nan])
    assert combine.tolist() == pytest.approx([0.5, 0.8])  # sans capteur : la météo seule
