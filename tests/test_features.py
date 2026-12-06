import torch

from smart_farming.models.features import creer_modele, extraire_lot


def test_extraire_lot_donne_1280_caracteristiques():
    modele = creer_modele(pretrained=False)  # pas de téléchargement pour le test
    X = extraire_lot(modele, torch.rand(2, 3, 224, 224))  # 2 fausses images
    assert X.shape == (2, 1280)
