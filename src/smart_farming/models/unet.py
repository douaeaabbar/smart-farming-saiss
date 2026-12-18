"""T9b - U-Net qui détecte les zones anormales sur UNE image Sentinel-2, suivi dans MLflow.

Lancer depuis la racine du projet :
    uv run python -m smart_farming.models.unet
"""

import argparse
import json
import time
from pathlib import Path

import mlflow
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.figure import Figure
from torch import nn
from torch.utils.data import DataLoader, Dataset

from smart_farming.models.patches import FICHIER_PATCHES, IGNORE

GRAINE = 42
FICHIER_MODELE = Path("models/unet_anomalies.pt")
FICHIER_METRIQUES = Path("reports/metriques_t9.json")
FIGURE_EXEMPLES = Path("reports/t9_exemples.png")
EXPERIENCE = "t9-unet-anomalies"


class BlocDouble(nn.Module):
    """Deux convolutions 3×3 : le motif de base du U-Net."""

    def __init__(self, entree: int, sortie: int):
        super().__init__()
        self.couches = nn.Sequential(
            nn.Conv2d(entree, sortie, 3, padding=1),
            nn.BatchNorm2d(sortie),
            nn.ReLU(inplace=True),
            nn.Conv2d(sortie, sortie, 3, padding=1),
            nn.BatchNorm2d(sortie),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.couches(x)


class UNet(nn.Module):
    """Descente (on résume l'image), fond, remontée (on redessine) + raccourcis entre niveaux."""

    def __init__(self, canaux: int = 7, base: int = 16):
        super().__init__()
        self.desc1 = BlocDouble(canaux, base)
        self.desc2 = BlocDouble(base, base * 2)
        self.desc3 = BlocDouble(base * 2, base * 4)
        self.fond = BlocDouble(base * 4, base * 8)
        self.reduire = nn.MaxPool2d(2)
        self.agrandir3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.mont3 = BlocDouble(base * 8, base * 4)
        self.agrandir2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.mont2 = BlocDouble(base * 4, base * 2)
        self.agrandir1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.mont1 = BlocDouble(base * 2, base)
        self.sortie = nn.Conv2d(base, 1, 1)  # un score par pixel : anomalie ou non

    def forward(self, x):
        d1 = self.desc1(x)  # 128 × 128
        d2 = self.desc2(self.reduire(d1))  # 64 × 64
        d3 = self.desc3(self.reduire(d2))  # 32 × 32
        f = self.fond(self.reduire(d3))  # 16 × 16
        m3 = self.mont3(torch.cat([self.agrandir3(f), d3], dim=1))  # raccourci : détails fins
        m2 = self.mont2(torch.cat([self.agrandir2(m3), d2], dim=1))
        m1 = self.mont1(torch.cat([self.agrandir1(m2), d1], dim=1))
        return self.sortie(m1)


def perte(logits: torch.Tensor, cible: torch.Tensor, poids_anomalie: torch.Tensor):
    """Entropie croisée pondérée + Dice, en ignorant les pixels sans étiquette."""
    cible = cible.unsqueeze(1)
    valide = (cible != IGNORE).float()
    y = (cible == 1).float()
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none", pos_weight=poids_anomalie)
    bce = (bce * valide).sum() / valide.sum().clamp(min=1)
    proba = torch.sigmoid(logits) * valide
    intersection = (proba * y).sum()
    dice = 1 - (2 * intersection + 1) / (proba.sum() + (y * valide).sum() + 1)
    return bce + dice


def iou(prediction: np.ndarray, cible: np.ndarray) -> float:
    """Intersection sur union de la classe « anomalie », pixels sans étiquette exclus."""
    valide = cible != IGNORE
    p, c = (prediction == 1) & valide, (cible == 1) & valide
    union = (p | c).sum()
    return float((p & c).sum() / union) if union else 1.0


class Patches(Dataset):
    def __init__(self, X: np.ndarray, Y: np.ndarray, augmenter: bool = False):
        self.X, self.Y, self.augmenter = X, Y, augmenter

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = torch.from_numpy(self.X[i].astype(np.float32))
        y = torch.from_numpy(self.Y[i].astype(np.int64))
        if self.augmenter:  # retournements aléatoires : plus d'exemples sans nouvelles données
            if torch.rand(1) < 0.5:
                x, y = x.flip(-1), y.flip(-1)
            if torch.rand(1) < 0.5:
                x, y = x.flip(-2), y.flip(-2)
        return x, y


def predire(modele: nn.Module, chargeur: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    modele.eval()
    predictions, cibles = [], []
    with torch.inference_mode():
        for x, y in chargeur:
            predictions.append((modele(x)[:, 0] > 0).numpy().astype(np.uint8))
            cibles.append(y.numpy())
    return np.concatenate(predictions), np.concatenate(cibles)


def tracer_exemples(X, cibles, predictions, fichier: Path, nb: int = 4) -> None:
    """Fausses couleurs (PIR, rouge, red edge), vraie anomalie, anomalie prédite."""
    nb_anomalies = (cibles == 1).sum(axis=(1, 2))
    choix = np.argsort(nb_anomalies)[-nb:]
    fig = Figure(figsize=(9, 3 * nb))
    axes = fig.subplots(nb, 3)
    for ligne, k in enumerate(choix):
        couleurs = np.clip(X[k][[2, 0, 1]].astype(np.float32).transpose(1, 2, 0) / 0.4, 0, 1)
        vraie = np.where(cibles[k] == IGNORE, 0.5, cibles[k])  # gris = sans étiquette
        for axe, image, titre in zip(
            axes[ligne],
            [couleurs, vraie, predictions[k]],
            ["Image (PIR, rouge, red edge)", "Anomalie (pseudo-étiquette)", "Prédiction U-Net"],
            strict=True,
        ):
            axe.imshow(image, cmap=None if image.ndim == 3 else "magma", vmin=0, vmax=1)
            axe.set_title(titre, fontsize=9)
            axe.axis("off")
    fig.tight_layout()
    fig.savefig(fichier, dpi=110)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epoques", type=int, default=25)
    parser.add_argument("--base", type=int, default=16, help="largeur du réseau")
    parser.add_argument("--lot", type=int, default=16)
    args = parser.parse_args()
    torch.manual_seed(GRAINE)

    donnees = np.load(FICHIER_PATCHES)
    X, Y, ensemble = donnees["X"], donnees["Y"], donnees["ensemble"]
    jeux = {e: (X[ensemble == e], Y[ensemble == e]) for e in ["train", "val", "test"]}
    y_train = jeux["train"][1]
    part = (y_train == 1).sum() / (y_train != IGNORE).sum()
    poids = min(float((1 - part) / part), 10.0)  # anomalies rares : on leur donne plus de poids
    poids_anomalie = torch.tensor(poids, dtype=torch.float32)

    def chargeur(e: str, melanger: bool = False) -> DataLoader:
        jeu = Patches(*jeux[e], augmenter=melanger)
        return DataLoader(jeu, batch_size=args.lot, shuffle=melanger)

    train, val, test = chargeur("train", True), chargeur("val"), chargeur("test")
    modele = UNet(canaux=X.shape[1], base=args.base)
    optimiseur = torch.optim.Adam(modele.parameters(), lr=1e-3)
    FICHIER_MODELE.parent.mkdir(parents=True, exist_ok=True)
    print(f"Patches : train {len(train.dataset)}, val {len(val.dataset)}, test {len(test.dataset)}")
    print(f"Pixels anormaux dans train : {part:.1%} ; poids des anomalies : {poids_anomalie:.1f}")

    mlflow.set_experiment(EXPERIENCE)
    with mlflow.start_run(run_name=f"unet-base{args.base}"):
        mlflow.log_params({**vars(args), "part_anomalies_train": round(float(part), 4)})
        meilleur, debut = -1.0, time.time()
        for epoque in range(1, args.epoques + 1):
            modele.train()
            somme = 0.0
            for x, y in train:
                optimiseur.zero_grad()
                valeur = perte(modele(x), y, poids_anomalie)
                valeur.backward()
                optimiseur.step()
                somme += valeur.item() * len(x)
            iou_val = iou(*predire(modele, val))
            mlflow.log_metrics(
                {"perte_train": somme / len(train.dataset), "iou_val": iou_val}, step=epoque
            )
            print(
                f"Époque {epoque:2d} : perte {somme / len(train.dataset):.3f}, IoU val "
                f"{iou_val:.3f} ({time.time() - debut:.0f} s)",
                flush=True,
            )
            if iou_val > meilleur:  # on garde le meilleur modèle selon la validation
                meilleur = iou_val
                torch.save(modele.state_dict(), FICHIER_MODELE)

        modele.load_state_dict(torch.load(FICHIER_MODELE))
        predictions, cibles = predire(modele, test)
        iou_test = iou(predictions, cibles)
        valide = cibles != IGNORE
        reference = float((cibles[valide] == 1).mean())  # IoU si on prédit « anomalie » partout
        metriques = {"iou_val": meilleur, "iou_test": iou_test, "iou_reference_test": reference}
        mlflow.log_metrics(metriques)
        mlflow.log_artifact(str(FICHIER_MODELE))
        tracer_exemples(jeux["test"][0], cibles, predictions, FIGURE_EXEMPLES)
        mlflow.log_artifact(str(FIGURE_EXEMPLES))

    FICHIER_METRIQUES.write_text(json.dumps(metriques, indent=2))
    print(f"IoU test = {iou_test:.3f} (référence « tout anomalie » : {reference:.3f})")


if __name__ == "__main__":
    main()
