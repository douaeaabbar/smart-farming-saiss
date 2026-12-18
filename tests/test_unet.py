import numpy as np
import torch

from smart_farming.models.patches import (
    IGNORE,
    decouper,
    ensemble_selon_colonne,
    masque_anomalie,
)
from smart_farming.models.unet import UNet, iou, perte


def test_masque_anomalie():
    z = np.array([[-2.0, 0.0], [np.nan, -1.5]])
    assert masque_anomalie(z).tolist() == [[1, 0], [IGNORE, 1]]


def test_decouper_laisse_les_bords():
    morceaux = decouper(np.zeros((7, 300, 260)), 128)
    assert len(morceaux) == 4 and morceaux[0][2].shape == (7, 128, 128)


def test_separation_spatiale():
    attendu = ["train"] * 5 + ["val"] + ["test"] * 2
    assert [ensemble_selon_colonne(j, 8) for j in range(8)] == attendu


def test_unet_garde_la_taille_de_l_image():
    assert UNet(canaux=7, base=8)(torch.rand(2, 7, 128, 128)).shape == (2, 1, 128, 128)


def test_iou_ignore_les_pixels_sans_etiquette():
    assert iou(np.array([[1, 1, 0]]), np.array([[1, IGNORE, 0]])) == 1.0


def test_perte_finie_meme_sans_etiquette():
    logits = torch.zeros(1, 1, 2, 2)
    cible = torch.full((1, 2, 2), IGNORE)
    assert torch.isfinite(perte(logits, cible, torch.tensor(1.0)))
