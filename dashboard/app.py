"""T6 et T16 - Tableau de bord : zones à risque et indices de la saison 2025-2026 sur le Saïss.

Lancer depuis la racine du projet :
    uv run streamlit run dashboard/app.py
"""

import json

import folium
import h3
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import xarray as xr
from streamlit_folium import st_folium

from smart_farming.ingestion.meteo import FICHIER_METEO
from smart_farming.iot.simulateur import FICHIER_CAPTEURS, FICHIER_JOURNALIER
from smart_farming.processing.indices import FICHIER_INDICES, FICHIER_SERIES
from smart_farming.processing.zones import FICHIER_ZONES
from smart_farming.risk.score import FICHIER_SCORES
from smart_farming.visualisation import (
    DESCRIPTIONS,
    en_image_coloree,
    geojson_risque,
    limites_wgs84,
)

st.set_page_config(page_title="Smart Farming Saïss", layout="wide")
CENTRE_AOI = [33.93, -5.21]


@st.cache_resource  # ouvert une seule fois, partagé entre les rafraîchissements
def ouvrir_indices() -> xr.Dataset:
    return xr.open_zarr(FICHIER_INDICES)


@st.cache_data
def lire_series() -> pd.DataFrame:
    return pd.read_csv(FICHIER_SERIES, parse_dates=["time"])


@st.cache_data
def lire_risque() -> tuple[pd.DataFrame, dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scores = pd.read_parquet(FICHIER_SCORES)
    zones = json.loads(FICHIER_ZONES.read_text())
    capteurs = pd.read_csv(FICHIER_CAPTEURS)
    sol = pd.read_parquet(FICHIER_JOURNALIER, columns=["date", "capteur", "humidite"])
    meteo = pd.read_parquet(FICHIER_METEO, columns=["date", "pluie", "bilan_30j"])
    return scores, zones, capteurs, sol, meteo


def vue_risque() -> None:
    scores, zones, capteurs, sol, meteo = lire_risque()
    dates = sorted(scores["date"].dt.date.unique())
    with st.sidebar:
        date_novembre = next((d for d in dates if d.month == 11 and d.day >= 15), dates[0])
        date = st.select_slider("Date de l'analyse", options=dates, value=date_novembre)
        st.caption(
            "Score de 0 à 100 par hexagone : vigueur 30 %, eau des feuilles 30 %, "
            "météo et sol 25 %, IA 15 % (à venir). Niveau confirmé sur 2 dates claires."
        )
    jour = pd.Timestamp(date)
    du_jour = scores[scores["date"] == jour]
    meteo_jour = meteo[meteo["date"] == jour].iloc[0]

    st.title("Smart Farming Saïss : zones à risque")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Zones rouges", int((du_jour["niveau_confirme"] == 2).sum()))
    col2.metric("Zones orange", int((du_jour["niveau_confirme"] == 1).sum()))
    col3.metric("Zones analysées", f"{du_jour['score'].notna().sum()} / {len(du_jour)}")
    col4.metric("Bilan hydrique 30 j", f"{meteo_jour['bilan_30j']:.0f} mm")

    carte = folium.Map(location=CENTRE_AOI, zoom_start=12, tiles="OpenStreetMap")
    folium.GeoJson(
        geojson_risque(zones, du_jour),
        name="Zones à risque",
        style_function=lambda entite: {
            "fillColor": entite["properties"]["couleur"],
            "color": entite["properties"]["couleur"],
            "weight": 0.5,
            "fillOpacity": 0.15 if entite["properties"]["niveau"] == "vert" else 0.65,
        },
        tooltip=folium.GeoJsonTooltip(
            fields=["niveau", "score", "cause"], aliases=["Niveau", "Score", "Cause"]
        ),
    ).add_to(carte)

    sol_jour = sol[sol["date"] == jour].set_index("capteur")["humidite"]
    for capteur in capteurs.itertuples():
        lat, lon = h3.cell_to_latlng(capteur.h3)
        irrigation = "irrigué" if capteur.irrigue else "non irrigué"
        humidite = sol_jour[capteur.capteur]
        folium.CircleMarker(
            [lat, lon],
            radius=6,
            color="#2171b5",
            fill=True,
            fill_opacity=0.9,
            tooltip=f"Capteur {capteur.capteur} ({irrigation}) : sol {humidite:.1f} %",
        ).add_to(carte)
    folium.LayerControl().add_to(carte)
    st_folium(carte, height=560, use_container_width=True, returned_objects=[])

    st.subheader("Zones à visiter en priorité")
    alertes = du_jour[du_jour["niveau_confirme"] >= 1].sort_values("score", ascending=False)
    if alertes.empty:
        st.info("Aucune zone orange ou rouge confirmée à cette date.")
    else:
        colonnes = ["h3", "score", "cause", "z_ndvi", "z_ndmi", "humidite"]
        st.dataframe(alertes[colonnes].head(10).round(2), hide_index=True)

    st.subheader("Part des zones en alerte sur la saison")
    parts = scores.groupby("date")["niveau_confirme"].agg(
        orange=lambda n: (n == 1).mean(), rouge=lambda n: (n == 2).mean()
    )
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(parts.index, parts["orange"] * 100, marker="o", color="#fd8d3c", label="orange")
    ax.plot(parts.index, parts["rouge"] * 100, marker="o", color="#d73027", label="rouge")
    ax.axvline(jour, color="black", linestyle="--", label="date affichée")
    ax.set_ylabel("% des zones")
    ax.grid(alpha=0.3)
    ax.legend()
    st.pyplot(fig)


def vue_indices() -> None:
    indices = ouvrir_indices()
    series = lire_series()
    dates = list(series["time"].dt.date)
    with st.sidebar:
        nom = st.radio("Indice", ["ndvi", "ndmi", "ndre"], format_func=str.upper)
        date_pic = dates[series["ndvi"].idxmax()]
        date = st.select_slider("Date de l'image", options=dates, value=date_pic)
        st.caption(DESCRIPTIONS[nom])

    i = dates.index(date)
    carte = indices[nom].isel(time=i).sortby("y", ascending=False).compute()  # nord en haut

    st.title("Smart Farming Saïss : état des cultures")
    col1, col2, col3 = st.columns(3)
    col1.metric(f"{nom.upper()} moyen", f"{float(carte.mean()):.2f}")
    col2.metric("Pixels sans nuage", f"{float(carte.notnull().mean()):.0%}")
    col3.metric("Date", date.strftime("%d/%m/%Y"))

    limites = limites_wgs84(carte["x"].values, carte["y"].values)
    centre = [(limites[0][0] + limites[1][0]) / 2, (limites[0][1] + limites[1][1]) / 2]
    m = folium.Map(location=centre, zoom_start=12, tiles="OpenStreetMap")
    folium.raster_layers.ImageOverlay(
        image=en_image_coloree(carte.values, nom),
        bounds=limites,
        opacity=0.75,
        mercator_project=True,  # ajuste l'image à la projection de la carte web
        name=nom.upper(),
    ).add_to(m)
    folium.LayerControl().add_to(m)
    st_folium(m, height=600, use_container_width=True, returned_objects=[])

    st.subheader(f"{nom.upper()} moyen sur la saison")
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(series["time"], series[nom], marker="o")
    ax.axvline(series["time"][i], color="red", linestyle="--", label="date affichée")
    ax.grid(alpha=0.3)
    ax.legend()
    st.pyplot(fig)


with st.sidebar:
    st.header("Smart Farming Saïss")
    vue = st.radio("Vue", ["Zones à risque", "Indices de végétation"])

if vue == "Zones à risque":
    vue_risque()
else:
    vue_indices()
