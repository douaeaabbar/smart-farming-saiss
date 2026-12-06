import numpy as np

from smart_farming.visualisation import en_image_coloree, limites_wgs84


def test_image_coloree_rend_les_nuages_transparents():
    valeurs = np.array([[0.1, np.nan], [0.5, 0.8]])
    image = en_image_coloree(valeurs, "ndvi")
    assert image.shape == (2, 2, 4)  # rouge, vert, bleu, transparence
    assert image[0, 1, 3] == 0  # le pixel NaN (nuage) est transparent
    assert image[0, 0, 3] > 0  # les autres sont visibles


def test_limites_wgs84_point_connu():
    # en UTM 30N, x = 500 000 m et y = 0 m tombent sur le méridien -3° et l'équateur
    (sud, ouest), (nord, est) = limites_wgs84(np.array([500_000.0]), np.array([0.0]))
    assert abs(ouest + 3) < 0.01 and abs(est + 3) < 0.01
    assert abs(sud) < 0.01 and abs(nord) < 0.01
    assert sud < nord and ouest < est
