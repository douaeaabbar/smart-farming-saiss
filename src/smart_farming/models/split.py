"""T5 - Séparation train / val / test des images PlantVillage."""

import hashlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DOSSIER_IMAGES = Path("data/raw/plantvillage")
FICHIER_SPLIT = Path("data/processed/plantvillage/split.csv")
GRAINE = 42


def empreinte(fichier: Path) -> str:
    return hashlib.md5(fichier.read_bytes()).hexdigest()


def retirer_doublons(df: pd.DataFrame) -> pd.DataFrame:
    """Supprime les doublons d'images (même empreinte) dans le DataFrame."""
    return df.drop_duplicates(subset=["empreinte"])


def separer(df: pd.DataFrame, graine: int = GRAINE) -> pd.DataFrame:
    """Sépare le tableau en train (70 %), val (15 %) et test (15 %), stratifié par classe."""
    # 70 % pour apprendre, 30 % mis de côté
    train, reste = train_test_split(df, test_size=0.30, stratify=df["classe"], random_state=graine)
    # la moitié du reste (15 % du total) pour la validation, l'autre pour le test
    val, test = train_test_split(
        reste, test_size=0.50, stratify=reste["classe"], random_state=graine
    )
    return pd.concat(
        [
            train.assign(ensemble="train"),
            val.assign(ensemble="val"),
            test.assign(ensemble="test"),
        ]
    )


EXTENSIONS = {".jpg", ".jpeg", ".png"}


def lister_images(dossier: Path) -> pd.DataFrame:
    """Une ligne par image : chemin, classe (nom du dossier parent), empreinte MD5."""
    lignes = [
        {
            "chemin": fichier.as_posix(),
            "classe": fichier.parent.name,
            "empreinte": empreinte(fichier),
        }
        for fichier in sorted(dossier.rglob("*"))
        if fichier.suffix.lower() in EXTENSIONS
    ]
    return pd.DataFrame(lignes)


def main() -> None:
    df = lister_images(DOSSIER_IMAGES)
    print(f"Images trouvées : {len(df)} ({df['classe'].nunique()} classes)")

    # un même contenu rangé dans deux classes différentes = étiquette douteuse
    conflits = df.groupby("empreinte")["classe"].nunique()
    print(f"Doublons avec des classes différentes : {(conflits > 1).sum()}")

    df = retirer_doublons(df)
    print(f"Après retrait des doublons : {len(df)}")

    df = separer(df)
    print(df["ensemble"].value_counts().to_string())

    FICHIER_SPLIT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(FICHIER_SPLIT, index=False)
    print(f"Écrit : {FICHIER_SPLIT}")


if __name__ == "__main__":
    main()
