import numpy as np
import pandas as pd
import pytest

from smart_farming.ingestion.meteo import bilan_glissant, saison


def test_saison_commence_en_septembre():
    dates = pd.Series(pd.to_datetime(["2025-08-31", "2025-09-01", "2026-03-18"]))
    assert saison(dates).tolist() == [2024, 2025, 2025]


def test_bilan_glissant():
    df = pd.DataFrame({"pluie": [10, 0, 0, 0], "et0": [2, 2, 2, 2]})
    bilan = bilan_glissant(df, fenetre=3)
    assert np.isnan(bilan[1])  # pas encore 3 jours d'historique
    assert bilan[2] == pytest.approx(4)  # 8 - 2 - 2
    assert bilan[3] == pytest.approx(-6)  # -2 - 2 - 2 : déficit
