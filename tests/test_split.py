import pandas as pd

from smart_farming.models.split import retirer_doublons, separer


def faux_tableau():
    # 2 classes x 20 images, toutes différentes
    lignes = [
        {"chemin": f"{c}/{i}.jpg", "classe": c, "empreinte": f"{c}{i}"}
        for c in ["sain", "malade"]
        for i in range(20)
    ]
    return pd.DataFrame(lignes)


def test_retirer_doublons():
    df = faux_tableau()
    df.loc[1, "empreinte"] = df.loc[0, "empreinte"]  # l'image 1 est une copie de l'image 0
    assert len(retirer_doublons(df)) == 39


def test_separer_proportions_et_sans_chevauchement():
    df = separer(faux_tableau(), graine=42)
    compte = df["ensemble"].value_counts()
    assert compte["train"] == 28 and compte["val"] == 6 and compte["test"] == 6
    # stratifié : chaque classe est présente dans le test
    assert set(df[df["ensemble"] == "test"]["classe"]) == {"sain", "malade"}


def test_separer_reproductible():
    a = separer(faux_tableau(), graine=42)
    b = separer(faux_tableau(), graine=42)
    assert a["ensemble"].tolist() == b["ensemble"].tolist()
