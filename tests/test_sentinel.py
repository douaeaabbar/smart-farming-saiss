import numpy as np
import xarray as xr

from smart_farming.ingestion.sentinel import fraction_claire


def test_fraction_claire():
    # Deux dates, deux images de 2 x 2 pixels

    scl = xr.DataArray(
        np.array([[[4, 4], [9, 5]], [[8, 9], [3, 0]]]),
        dims=("time", "y", "x"),
    )

    cube = xr.Dataset({"SCL": scl})

    fractions = fraction_claire(cube)

    assert fractions.values.tolist() == [0.75, 0.0]
