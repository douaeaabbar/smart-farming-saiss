import numpy as np
import pytest
import xarray as xr

from smart_farming.processing.indices import en_reflectance, indice_normalise


def test_en_reflectance_retire_le_decalage():
    brut = xr.DataArray(np.array([1500, 6000, 11000]))
    assert en_reflectance(brut).values.tolist() == pytest.approx([0.05, 0.5, 1.0])


def test_en_reflectance_refuse_les_valeurs_impossibles():
    brut = xr.DataArray(np.array([687, 1000, 12990]))
    assert np.isnan(en_reflectance(brut).values).all()


def test_indice_normalise_vegetation_saine():
    # Exemple du cours : rouge 0,05 et proche infrarouge 0,50 → NDVI ≈ 0,82
    pir = xr.DataArray(np.array([0.50]))
    rouge = xr.DataArray(np.array([0.05]))
    assert indice_normalise(pir, rouge).item() == pytest.approx(0.818, abs=0.001)


def test_indice_normalise_reste_entre_moins_un_et_un():
    a = xr.DataArray(np.random.default_rng(0).uniform(0, 1, 1000))
    b = xr.DataArray(np.random.default_rng(1).uniform(0, 1, 1000))
    resultat = indice_normalise(a, b)
    assert float(resultat.min()) >= -1 and float(resultat.max()) <= 1


def test_indice_normalise_garde_les_nuages_masques():
    a = xr.DataArray(np.array([0.5, np.nan]))  # le 2e pixel était un nuage
    b = xr.DataArray(np.array([0.1, 0.1]))
    assert np.isnan(indice_normalise(a, b).values[1])
