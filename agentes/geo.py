"""Utilidades de mapa: lectura de fichas, carga del grafo y geocodificación de direcciones.

Las direcciones de los clientes son cruces de calles ("Av. Amazonas y Av. Colón").
Primero se buscan en el propio grafo (offline): se toman los nodos donde se tocan las dos
calles. Si eso falla, se intenta ox.geocode (Nominatim, necesita internet).
"""
import math
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import osmnx as ox

from config import FICHAS, GRAFO

# Puntos de referencia que no son restaurantes ni cruces simples
REFERENCIAS = {
    "plaza foch": ("Mariscal Foch", "Reina Victoria"),
    "la foch": ("Mariscal Foch", "Reina Victoria"),
}

# Lugares conocidos fuera de la cobertura (para dar un mensaje claro sin geocodificar)
FUERA_COBERTURA = ["cumbaya", "tumbaco", "conocoto", "sangolqui", "valle de los chillos",
                   "quitumbe", "calderon", "carapungo", "pomasqui", "chillogallo", "nayon",
                   "puembo", "pifo", "tababela", "san antonio de pichincha", "mitad del mundo",
                   "guamani", "solanda", "la magdalena", "carcelen", "cotocollao", "el condado",
                   "la ecuatoriana", "turubamba", "aeropuerto"]

# Caja aproximada de las 4 parroquias (Mariscal Sucre, Iñaquito, Belisario Quevedo, Rumipamba)
BBOX_COBERTURA = {"lat_min": -0.2130, "lat_max": -0.1550, "lon_min": -78.5070, "lon_max": -78.4680}

STOP = {"av", "avenida", "calle", "gral", "general", "rio", "de", "del", "la", "las", "los",
        "el", "y", "e", "pasaje", "psje", "quito", "ecuador", "republica"}


def normalizar(txt: str) -> str:
    txt = unicodedata.normalize("NFD", str(txt).lower())
    txt = "".join(c for c in txt if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9 ]", " ", txt)


def tokens(txt: str) -> set:
    return {t for t in normalizar(txt).split() if t not in STOP}


# ---------------------------------------------------------------- fichas
def leer_fichas(ruta: Path = FICHAS) -> list[dict]:
    fichas = []
    for bloque in Path(ruta).read_text(encoding="utf-8").split("---\n")[1:]:
        campos = dict(l.split(": ", 1) for l in bloque.strip().splitlines() if ": " in l)
        if "LATITUD" in campos:
            campos["lat"] = float(campos["LATITUD"])
            campos["lon"] = float(campos["LONGITUD"])
            fichas.append(campos)
    return fichas


@lru_cache(maxsize=1)
def fichas_por_id() -> dict:
    return {f["ID"]: f for f in leer_fichas()}


# ---------------------------------------------------------------- grafo
@lru_cache(maxsize=1)
def cargar_grafo():
    return ox.load_graphml(GRAFO)


@lru_cache(maxsize=1)
def _indice_calles():
    """nombre de calle -> conjunto de nodos que toca."""
    G = cargar_grafo()
    idx = {}
    for u, v, d in G.edges(data=True):
        nombres = d.get("name")
        if not nombres:
            continue
        if isinstance(nombres, str):
            nombres = [nombres]
        for n in nombres:
            idx.setdefault(n, set()).update((u, v))
    return idx


def _nodos_de_calle(calle: str) -> set:
    buscados = tokens(calle)
    if not buscados:
        return set()
    nodos = set()
    for nombre, ns in _indice_calles().items():
        if buscados <= tokens(nombre):
            nodos |= ns
    return nodos


def haversine_m(lat1, lon1, lat2, lon2) -> float:
    r = 6371000
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def cruce_en_grafo(calle_a: str, calle_b: str):
    """Devuelve (lat, lon) del cruce de dos calles usando solo el grafo, o None."""
    G = cargar_grafo()
    if tokens(calle_a) == tokens(calle_b):   # "6 de Diciembre y 6 de Diciembre" no es un cruce
        return None
    na, nb = _nodos_de_calle(calle_a), _nodos_de_calle(calle_b)
    if not na or not nb:
        return None
    comunes = na & nb
    if comunes:
        n = next(iter(comunes))
        return G.nodes[n]["y"], G.nodes[n]["x"]
    # Avenidas con parterre: el cruce no comparte nodo exacto -> par de nodos más cercano (< 80 m)
    mejor = None
    for a in na:
        ya, xa = G.nodes[a]["y"], G.nodes[a]["x"]
        for b in nb:
            d = haversine_m(ya, xa, G.nodes[b]["y"], G.nodes[b]["x"])
            if mejor is None or d < mejor[0]:
                mejor = (d, a, b)
    if mejor and mejor[0] < 80:
        _, a, b = mejor
        return ((G.nodes[a]["y"] + G.nodes[b]["y"]) / 2, (G.nodes[a]["x"] + G.nodes[b]["x"]) / 2)
    return None


def en_cobertura(lat: float, lon: float) -> bool:
    b = BBOX_COBERTURA
    return b["lat_min"] <= lat <= b["lat_max"] and b["lon_min"] <= lon <= b["lon_max"]


def geocodificar(direccion: str) -> dict:
    """Ubica una dirección de entrega. Devuelve dict con ok, lat, lon, metodo y mensaje."""
    norm = normalizar(direccion)
    for ref, (a, b) in REFERENCIAS.items():
        if ref in norm:
            p = cruce_en_grafo(a, b)
            if p:
                return {"ok": True, "lat": p[0], "lon": p[1], "metodo": f"referencia ({a} y {b})"}

    partes = re.split(r"\s+y\s+|\s*&\s*|\s*/\s*", direccion, maxsplit=1, flags=re.I)
    if len(partes) == 2:
        p = cruce_en_grafo(partes[0], partes[1])
        if p:
            return _con_cobertura(direccion, p[0], p[1], "cruce en el grafo OSM")
    for lugar in FUERA_COBERTURA:
        if lugar in norm:
            return {"ok": False, "fuera_cobertura": True,
                    "mensaje": f"'{direccion}' está en {lugar.title()}, fuera de la zona de cobertura "
                               "(Mariscal Sucre, Iñaquito, Belisario Quevedo, Rumipamba). Política, sección 2."}
    calles_fuera = []
    if len(partes) == 2:
        # el grafo cubre 4 km alrededor de la zona: una calle que no aparece en él
        # probablemente está fuera de cobertura (o está mal escrita)
        calles_fuera = [c.strip() for c in partes if not _nodos_de_calle(c)]

    try:  # respaldo con internet (Nominatim)
        lat, lon = ox.geocode(f"{direccion}, Quito, Ecuador")
        return _con_cobertura(direccion, lat, lon, "ox.geocode (Nominatim)")
    except Exception as e:  # noqa: BLE001
        if calles_fuera:
            return {"ok": False, "posible_fuera_cobertura": True,
                    "mensaje": f"No encuentro {', '.join(calles_fuera)} en el mapa de la zona de cobertura "
                               "(Mariscal Sucre, Iñaquito, Belisario Quevedo, Rumipamba). Puede estar fuera "
                               "de cobertura (Política, sección 2) o mal escrita: confírmalo con el usuario."}
        return {"ok": False, "mensaje": f"No pude ubicar '{direccion}' ({type(e).__name__}). "
                                        "Pide al usuario un cruce de calles más preciso."}


def _con_cobertura(direccion, lat, lon, metodo):
    if not en_cobertura(lat, lon):
        return {"ok": False, "fuera_cobertura": True, "lat": lat, "lon": lon,
                "mensaje": f"'{direccion}' queda fuera de la zona de cobertura (Política, sección 2)."}
    return {"ok": True, "lat": round(lat, 6), "lon": round(lon, 6), "metodo": metodo}
