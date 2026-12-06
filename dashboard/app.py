"""T6 - Tableau de bord v0 : carte des indices de la saison 2025-2026 sur le Saïss.

Lancer depuis la racine du projet :
    uv run streamlit run dashboard/app.py
"""

import folium
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import xarray as xr
from streamlit_folium import st_folium

from smart_farming.processing.indices import FICHIER_INDICES, FICHIER_SERIES
from smart_farming.visualisation import DESCRIPTIONS, en_image_coloree, limites_wgs84

st.set_page_config(page_title="Smart Farming Saïss", layout="wide")


@st.cache_resource  # ouvert une seule fois, partagé entre les rafraîchissements
def ouvrir_indices() -> xr.Dataset:
    return xr.open_zarr(FICHIER_INDICES)


@st.cache_data
def lire_series() -> pd.DataFrame:
    return pd.read_csv(FICHIER_SERIES, parse_dates=["time"])


indices = ouvrir_indices()
series = lire_series()
dates = list(series["time"].dt.date)

# --- Panneau de gauche : les choix ---
with st.sidebar:
    st.header("Paramètres")
    nom = st.radio("Indice", ["ndvi", "ndmi", "ndre"], format_func=str.upper)
    date_pic = dates[series["ndvi"].idxmax()]
    date = st.select_slider("Date de l'image", options=dates, value=date_pic)
    st.caption(DESCRIPTIONS[nom])

i = dates.index(date)
carte = indices[nom].isel(time=i).sortby("y", ascending=False).compute()  # nord en haut

# --- En-tête ---
st.title("Smart Farming Saïss : état des cultures")
col1, col2, col3 = st.columns(3)
col1.metric(f"{nom.upper()} moyen", f"{float(carte.mean()):.2f}")
col2.metric("Pixels sans nuage", f"{float(carte.notnull().mean()):.0%}")
col3.metric("Date", date.strftime("%d/%m/%Y"))

# --- La carte ---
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

# --- La courbe de la saison ---
st.subheader(f"{nom.upper()} moyen sur la saison")
fig, ax = plt.subplots(figsize=(10, 3))
ax.plot(series["time"], series[nom], marker="o")
ax.axvline(series["time"][i], color="red", linestyle="--", label="date affichée")
ax.grid(alpha=0.3)
ax.legend()
st.pyplot(fig)
