import numpy as np

from smart_farming.models.train import entrainer, f1_macro


def test_entrainer_apprend_un_cas_simple():
    rng = np.random.default_rng(0)
    # deux groupes bien séparés : "sain" autour de 0, "malade" autour de 5
    X = np.vstack([rng.normal(0, 1, (30, 5)), rng.normal(5, 1, (30, 5))])
    y = np.array(["sain"] * 30 + ["malade"] * 30)
    modele = entrainer(X, y, C=1.0)
    assert f1_macro(modele, X, y) > 0.95
