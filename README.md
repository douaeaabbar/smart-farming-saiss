# Smart Farming Saïss — Surveillance intelligente des cultures

Détecter tôt les zones agricoles en manque d'eau ou malades dans la plaine du Saïss (Maroc), à partir d'images satellite, de données météo, de capteurs IoT et d'intelligence artificielle.

> Projet en cours de réalisation — Master Ingénierie des Systèmes d'Information (IA & Systèmes Intelligents), SUPMTI Rabat.

## Problématique

L'agriculture est un pilier de l'économie marocaine : emplois ruraux, alimentation, exportations. Dans la plaine du Saïss, la baisse des nappes et les sécheresses répétées rendent les cultures de plus en plus vulnérables. Aujourd'hui, on repère une zone en manque d'eau ou malade par des visites sur le terrain, souvent trop tard pour éviter les pertes.

**Comment détecter tôt et localiser ces zones, automatiquement et à faible coût, grâce aux données satellite et à l'IA ?**

## La solution en bref

- **Le satellite** (Sentinel-2) repère les zones où les plantes vont mal : le symptôme.
- **La météo et les capteurs** disent si c'est à cause du manque d'eau : la cause.
- **Le drone** regarde de près pour trouver où exactement est le problème, et **la photo de feuille** dit quelle maladie c'est.
- **Le score de risque** donne une note de 0 à 100 à chaque zone, avec sa cause principale.
- **La carte interactive** montre à l'agronome où aller en premier.

## Architecture

```mermaid
flowchart TD
    S2[Sentinel-2] --> ING[Ingestion]
    DR[Drone simulé] --> ING
    OM[Open-Meteo] --> ING
    IOT[Capteurs IoT simulés - MQTT] --> ING
    ING --> PRE[Prétraitement : nuages, NDVI / NDMI / NDRE, zones H3]
    PRE --> CLS[Classification des maladies - EfficientNet]
    PRE --> SEG[Segmentation des anomalies - U-Net]
    PRE --> RISK[Score de risque par zone]
    CLS --> RISK
    SEG --> RISK
    RISK --> DB[(PostGIS)]
    DB --> API[API FastAPI]
    API --> DASH[Dashboard Streamlit + carte]
```

Transverse : DVC et MLflow (MLOps), Airflow (orchestration), Docker, GitHub Actions et Azure (DevOps).

 Documentation détaillée de chaque bloc : *lien à ajouter*

## Stack technique

| Domaine | Outils |
|---|---|
| Géospatial | Sentinel-2 (STAC, Planetary Computer), xarray, rasterio, GeoPandas, H3 |
| IA | PyTorch, timm (EfficientNet), segmentation-models-pytorch (U-Net) |
| MLOps | DVC, MLflow |
| IoT | MQTT, paho-mqtt, Mosquitto |
| Données et API | PostgreSQL + PostGIS, SQLAlchemy, FastAPI, Pydantic |
| Visualisation | Streamlit, Folium, Plotly |
| Orchestration | Apache Airflow |
| DevOps | uv, ruff, pre-commit, pytest, Docker Compose, GitHub Actions, Azure Container Apps |

## Structure du dépôt

```
smart-farming-saiss/
├── src/smart_farming/
│   ├── ingestion/     # récupération et validation des données
│   ├── processing/    # nuages, indices, zones H3
│   ├── models/        # classification et segmentation
│   ├── risk/          # score de risque
│   ├── iot/           # simulateur de capteurs
│   └── db/            # tables PostGIS
├── api/               # API FastAPI
├── dashboard/         # application Streamlit
├── dags/              # pipeline Airflow
├── config/            # paramètres (AOI, poids du score…)
├── notebooks/         # explorations
├── tests/             # tests pytest
├── docs/              # documentation
└── data/              # données (non versionnées dans Git, gérées par DVC)
```

## Installation

Prérequis : [uv](https://docs.astral.sh/uv/) et Git.

```bash
git clone https://github.com/douaeaabbar/smart-farming-saiss.git
cd smart-farming-saiss
uv sync                        # installe Python 3.12 et les dépendances
uv run pre-commit install      # active les vérifications avant chaque commit
uv run pytest                  # lance les tests
```

## Avancement

- [x] Spécification (problématique, données, métriques, critères d'acceptation)
- [x] T1 — Dépôt et environnement de travail
- [x] T2 — Test d'accès aux 5 sources de données
- [x] T3 — Images Sentinel-2 de la saison 2025-2026, masque des nuages
- [x] T4 — Indices NDVI, NDMI, NDRE et séries temporelles
- [x] T5 — Modèle de base de classification des maladies (MLflow)
- [x] T6 — Carte v0 dans Streamlit
- [ ] Segmentation, score de risque, IoT, PostGIS, API, Airflow, Docker, CI/CD, Azure

## Zone d'étude

Environ 20 × 20 km autour d'Aïn Taoujdate, au cœur de la plaine du Saïss (longitude −5,32 à −5,10 ; latitude 33,84 à 34,02). Saison suivie : octobre 2025 à juin 2026, comparée aux 5 saisons précédentes.

## Limites connues

- Les zones signalées sont des **anomalies détectées** : elles demandent une vérification sur le terrain par un agronome.
- Le drone et les capteurs IoT sont **simulés** ; les images aériennes d'entraînement (Agriculture-Vision) proviennent de fermes américaines.
- Les maladies de l'olivier et des céréales ne sont pas couvertes (absentes du jeu PlantVillage).
- La météo provient de modèles (Open-Meteo), pas d'une station installée sur les parcelles.

## Auteure

**Douae Aabbar** — Master Ingénierie des Systèmes d'Information (IA & Systèmes Intelligents), SUPMTI Rabat
LinkedIn : https://www.linkedin.com/in/douae-aabbar2002/

## Licence

MIT — voir [LICENSE](LICENSE).

## Premiers résultats

### Indices de végétation (T4)
![NDVI de l'AOI du Saïss le 18 mars 2026](reports/figures/carte_ndvi.png)
![Indices moyens sur l'AOI du Saïss](reports/figures/series_indices.png)

### Détection des maladies des feuilles (T5)
EfficientNet-B0 pré-entraîné et figé (extracteur de 1 280 caractéristiques) + régression logistique, sur 21 classes PlantVillage (pommier, vigne, pomme de terre, tomate), après retrait des doublons et séparation stratifiée 70 / 15 / 15.

| Métrique (ensemble de test, 4 129 images) | Valeur |
|---|---|
| F1 macro | **0,970** (cible ≥ 0,95) |
| Exactitude | 0,973 |

Les erreurs restent entre maladies d'une même plante ; la principale confusion oppose *Tomato Spider Mites* et *Tomato Target Spot* (taches dispersées similaires).

![Matrice de confusion sur le test](reports/t5_matrice_confusion.png)

### Tableau de bord v0 (T6)
```bash
uv run streamlit run dashboard/app.py
```
Carte interactive de l'indice choisi (NDVI, NDMI ou NDRE) pour chacune des 39 dates de la saison, avec la courbe des moyennes.

### Météo de la saison (T12)
![Pluie cumulée par saison](reports/meteo_cumul_pluie.png)

Automne 2025 très sec (2 mm en octobre pour une normale de 39 mm), puis hiver exceptionnellement pluvieux (décembre-janvier 3 à 4 fois la normale) : cohérent avec le retard de végétation (z NDVI négatif en novembre) puis la saison plus verte que la normale (z NDVI ≈ +1,4 en février-mars) détectés par le satellite.