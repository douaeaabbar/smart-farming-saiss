import numpy as np
import xarray as xr

from smart_farming.ingestion.historique import (
    decalage_selon_version,
    medianes_du_mois,
    mois_de_la_saison,
)


def test_mois_de_la_saison():
    mois = mois_de_la_saison(2020)
    assert mois[0] == (2020, 10) and mois[-1] == (2021, 6) and len(mois) == 9


def test_decalage_selon_version():
    assert decalage_selon_version("03.01") == 0  # avant janvier 2022 : pas de décalage
    assert decalage_selon_version("04.00") == 1000
    assert decalage_selon_version("05.11") == 1000


def test_medianes_du_mois_ignore_les_nuages():
    # 3 dates 1 pixel la date 2 est un nuage (SCL = 9)
    def bande(valeurs):
        tableau = np.array(valeurs, dtype=float).reshape(3, 1, 1)
        return xr.DataArray(tableau, dims=("time", "y", "x"))

    cube = xr.Dataset(
        {
            "B04": bande([1500, 9000, 1500]),
            "B08": bande([5000, 9000, 5000]),
            "B11": bande([3000, 9000, 3000]),
            "SCL": bande([4, 9, 4]),
        }
    )
    decalages = xr.DataArray([1000, 1000, 1000], dims="time")
    m = medianes_du_mois(cube, decalages).compute()
    # réflectances : rouge 0,05, PIR 0,40 -> NDVI = 0,35 / 0,45
    assert np.isclose(float(m["ndvi"].squeeze()), 0.35 / 0.45)
