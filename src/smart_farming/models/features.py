"""T5 - Extraction des caractéristiques EfficientNet-B0 (figé) pour chaque image."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from timm.data import create_transform, resolve_model_data_config
from torch.utils.data import DataLoader, Dataset

FICHIER_SPLIT = Path("data/processed/plantvillage/split.csv")
DOSSIER_SORTIE = Path("data/processed/features")
NOM_MODELE = "efficientnet_b0"
TAILLE_LOT = 64


def creer_modele(pretrained: bool = True) -> torch.nn.Module:
    # num_classes=0 : on retire la dernière couche, le réseau renvoie 1 280 caractéristiques
    modele = timm.create_model(NOM_MODELE, pretrained=pretrained, num_classes=0)
    return modele.eval()


class ImagesFeuilles(Dataset):
    def __init__(self, chemins, transformation):
        self.chemins = list(chemins)
        self.transformation = transformation

    def __len__(self):
        return len(self.chemins)

    def __getitem__(self, i):
        image = Image.open(self.chemins[i]).convert("RGB")
        return self.transformation(image)


@torch.inference_mode()
def extraire_lot(modele: torch.nn.Module, lot: torch.Tensor) -> np.ndarray:
    return modele(lot).numpy()


def extraire(modele, chemins, transformation) -> np.ndarray:
    chargeur = DataLoader(ImagesFeuilles(chemins, transformation), batch_size=TAILLE_LOT)
    resultats = []
    debut = time.time()
    for n, lot in enumerate(chargeur, start=1):
        resultats.append(extraire_lot(modele, lot))
        if n % 20 == 0 or n == len(chargeur):
            print(f"  lot {n}/{len(chargeur)} - {time.time() - debut:.0f} s", flush=True)
    return np.concatenate(resultats)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limite", type=int, help="essai rapide sur N images, rien n'est écrit")
    args = parser.parse_args()

    df = pd.read_csv(FICHIER_SPLIT)
    modele = creer_modele()
    transformation = create_transform(**resolve_model_data_config(modele), is_training=False)

    if args.limite:
        echantillon = df.sample(args.limite, random_state=42)
        debut = time.time()
        X = extraire(modele, echantillon["chemin"], transformation)
        par_image = (time.time() - debut) / len(echantillon)
        print(f"Forme : {X.shape} ; {par_image:.3f} s par image")
        print(f"Estimation pour {len(df)} images : {par_image * len(df) / 60:.0f} min")
        return

    DOSSIER_SORTIE.mkdir(parents=True, exist_ok=True)
    for ensemble in ["train", "val", "test"]:
        fichier = DOSSIER_SORTIE / f"{ensemble}.npz"
        if fichier.exists():  # reprise possible si le PC s'arrête en cours de route
            print(f"{ensemble} : déjà fait, on passe")
            continue
        partie = df[df["ensemble"] == ensemble]
        print(f"{ensemble} : {len(partie)} images", flush=True)
        X = extraire(modele, partie["chemin"], transformation)
        np.savez_compressed(
            fichier,
            X=X.astype(np.float32),
            classe=partie["classe"].to_numpy(dtype=str),
            chemin=partie["chemin"].to_numpy(dtype=str),
        )
        print(f"Écrit : {fichier}", flush=True)


if __name__ == "__main__":
    main()
