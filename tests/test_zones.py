import h3
import numpy as np
import pandas as pd
import pytest

from smart_farming.processing.zones import cellules_h3, moyennes_par_zone, normales, zscore


def test_zscore_avec_plancher():
    assert zscore(0.43, 0.55, 0.04) == pytest.approx(-3)
    # écart presque nul : on divise par le plancher 0,02 et pas par 0,001
    assert zscore(0.50, 0.55, 0.001) == pytest.approx(-2.5)


def test_moyennes_par_zone_ecarte_les_zones_trop_peu_couvertes():
    valeurs = np.array([[0.2, 0.4, np.nan], [0.6, 0.8, 0.9]])
    cellules = np.array([["a", "a", "b"], ["a", "a", "b"]])
    m = moyennes_par_zone(valeurs, cellules, pixels_min=2)
    assert m["a"] == pytest.approx(0.5)
    assert np.isnan(m["b"])  # un seul pixel valide (l'autre est un nuage) : zone écartée


def test_normales():
    ref = pd.DataFrame(
        {"h3": ["a"] * 3, "mois": [3] * 3, "ndvi": [0.5, 0.6, 0.7], "ndmi": [0.1, 0.1, 0.1]}
    )
    n = normales(ref)
    assert n.loc[0, "ndvi_mean"] == pytest.approx(0.6)
    assert n.loc[0, "ndvi_std"] == pytest.approx(0.1)
    assert n.loc[0, "nb_saisons"] == 3


def test_cellules_h3_resolution_8():
    c = cellules_h3(np.array([300_000.0]), np.array([3_760_000.0]))
    assert c.shape == (1, 1) and h3.get_resolution(c[0, 0]) == 8
