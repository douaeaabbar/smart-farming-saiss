"""T5 - Régression logistique sur les caractéristiques EfficientNet-B0, suivie dans MLflow."""

import json
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DOSSIER_FEATURES = Path("data/processed/features")
FICHIER_METRIQUES = Path("reports/metriques_t5.json")
FICHIER_RAPPORT = Path("reports/t5_rapport_classes.csv")
VALEURS_C = [0.01, 0.1, 1.0]
EXPERIENCE = "t5-maladies-feuilles"


def entrainer(X: np.ndarray, y: np.ndarray, C: float):
    # StandardScaler : met les 1 280 nombres à la même échelle avant la régression
    modele = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
    return modele.fit(X, y)


def f1_macro(modele, X: np.ndarray, y: np.ndarray) -> float:
    return f1_score(y, modele.predict(X), average="macro")


def charger(ensemble: str):
    donnees = np.load(DOSSIER_FEATURES / f"{ensemble}.npz")
    return donnees["X"], donnees["classe"]


def main() -> None:
    X_train, y_train = charger("train")
    X_val, y_val = charger("val")
    X_test, y_test = charger("test")

    mlflow.set_experiment(EXPERIENCE)
    meilleur = None  # (f1_val, C, modele, id de l'essai)
    for C in VALEURS_C:
        with mlflow.start_run(run_name=f"logreg-C{C}") as essai:
            modele = entrainer(X_train, y_train, C)
            f1_val = f1_macro(modele, X_val, y_val)
            mlflow.log_params(
                {"extracteur": "efficientnet_b0 fige", "classifieur": "logreg", "C": C}
            )
            mlflow.log_metric("f1_macro_val", f1_val)
            print(f"C={C} : F1 macro val = {f1_val:.4f}", flush=True)
            if meilleur is None or f1_val > meilleur[0]:
                meilleur = (f1_val, C, modele, essai.info.run_id)

    f1_val, C, modele, run_id = meilleur
    # le test n'est utilisé qu'une seule fois, pour le modèle choisi
    predictions = modele.predict(X_test)
    f1_test = f1_score(y_test, predictions, average="macro")
    exactitude = accuracy_score(y_test, predictions)
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics({"f1_macro_test": f1_test, "accuracy_test": exactitude})
        mlflow.sklearn.log_model(modele, name="modele")

    print(f"Meilleur C = {C} ; F1 macro test = {f1_test:.4f} ; exactitude test = {exactitude:.4f}")

    FICHIER_METRIQUES.parent.mkdir(parents=True, exist_ok=True)
    FICHIER_METRIQUES.write_text(
        json.dumps(
            {"C": C, "f1_macro_val": f1_val, "f1_macro_test": f1_test, "accuracy_test": exactitude},
            indent=2,
        )
    )
    rapport = classification_report(y_test, predictions, output_dict=True)
    pd.DataFrame(rapport).T.round(4).to_csv(FICHIER_RAPPORT)


if __name__ == "__main__":
    main()
