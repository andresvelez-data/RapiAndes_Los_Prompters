"""📍 Agente de Lugares (búsqueda semántica en Chroma + respaldo por nombre aproximado).

Mitigación de fallos semánticos (Clase 4): los embeddings fallan con errores de escritura o
nombres casi iguales ("Mc Donald´S", "Mc Donald'S", "Mc Donalds"). Por eso, antes de la
búsqueda semántica se compara el texto con los nombres de las fichas usando difflib.
"""
import json
import re
from difflib import SequenceMatcher
from functools import lru_cache

from langchain_core.tools import tool

from config import COL_LUGARES, DELTA_AMBIGUO, TOP_K_LUGARES
from agentes.geo import geocodificar, leer_fichas, normalizar

UMBRAL_FUZZY = 0.80      # parecido de nombre para aceptar el atajo por nombre
UMBRAL_SEMANTICO = 0.55  # por debajo -> "no encontré ese restaurante"

PALABRAS_VACIAS = {"restaurante", "restaurant", "el", "la", "los", "las", "de", "del", "en"}


def _limpio(txt):
    return " ".join(t for t in normalizar(re.sub(r"['´’]", "", txt)).split() if t not in PALABRAS_VACIAS)


def _ficha_corta(meta, score, metodo):
    return {"id": meta["id"] if "id" in meta else meta["ID"],
            "nombre": meta.get("nombre") or meta.get("Nombre"),
            "direccion": meta.get("direccion") or meta.get("Dirección"),
            "parroquia": meta.get("parroquia") or meta.get("Parroquia"),
            "lat": meta.get("lat"), "lon": meta.get("lon"),
            "score": round(score, 3), "metodo": metodo}


def por_nombre(consulta: str):
    """Coincidencia aproximada con los nombres de las 120 fichas."""
    q = _limpio(consulta)
    if not q:
        return []
    res = []
    for f in leer_fichas():
        n = _limpio(f["Nombre"])
        r = SequenceMatcher(None, q, n).ratio()
        qc, nc = q.replace(" ", ""), n.replace(" ", "")   # "domino s" == "dominos"
        if len(qc) >= 3 and (qc == nc or f" {n} " in f" {q} " or f" {q} " in f" {n} "):
            r = max(r, 0.9)
        res.append((r, f))
    res.sort(key=lambda x: x[0], reverse=True)
    return res


@lru_cache(maxsize=1)
def _db():
    from ingesta import abrir
    return abrir(COL_LUGARES)


def semantica(consulta: str, k: int = TOP_K_LUGARES):
    pares = _db().similarity_search_with_score(consulta, k=k)
    return [(d.metadata, round(1 - dist, 3)) for d, dist in pares]


def buscar(consulta: str, k: int = TOP_K_LUGARES) -> dict:
    # 1) atajo por nombre (mitiga errores de escritura y nombres repetidos)
    nombres = por_nombre(consulta)
    if nombres and nombres[0][0] >= UMBRAL_FUZZY:
        top = nombres[0][0]
        cerca = [(r, f) for r, f in nombres if r >= max(UMBRAL_FUZZY, top - 0.06)]
        if len(cerca) == 1:
            return {"estado": "ENCONTRADO", "lugar": _ficha_corta(cerca[0][1], top, "nombre aproximado")}
        return {"estado": "AMBIGUO",
                "mensaje": "Hay varios restaurantes con ese nombre. Pregunta al usuario cuál es.",
                "opciones": [_ficha_corta(f, r, "nombre aproximado") for r, f in cerca[:5]]}

    # 2) búsqueda semántica (descripciones: "la marisquería de la Amazonas")
    pares = semantica(consulta, k)
    if not pares or pares[0][1] < UMBRAL_SEMANTICO:
        return {"estado": "NO_ENCONTRADO",
                "mensaje": f"No encontré '{consulta}' entre los restaurantes de RapiAndes.",
                "mas_parecidos": [_ficha_corta(m, s, "semántica") for m, s in pares[:3]]}
    s1 = pares[0][1]
    cerca = [(m, s) for m, s in pares if s1 - s < DELTA_AMBIGUO and _limpio(m["nombre"]) != ""]
    nombres_distintos = {m["id"] for m, _ in cerca}
    if len(nombres_distintos) > 1:
        return {"estado": "AMBIGUO",
                "mensaje": "Dos o más restaurantes tienen similitud parecida. Pregunta al usuario cuál es.",
                "opciones": [_ficha_corta(m, s, "semántica") for m, s in cerca]}
    return {"estado": "ENCONTRADO", "lugar": _ficha_corta(pares[0][0], s1, "semántica")}


@tool
def buscar_restaurante(consulta: str) -> str:
    """Ubica un restaurante de RapiAndes por nombre o descripción ("Pizza Planet",
    "la marisquería de la Amazonas"). Devuelve ENCONTRADO con id, nombre, dirección y
    coordenadas; AMBIGUO con opciones (pregunta al usuario cuál); o NO_ENCONTRADO."""
    return json.dumps(buscar(consulta), ensure_ascii=False)


@tool
def ubicar_direccion(direccion: str) -> str:
    """Ubica una dirección de entrega o la posición del repartidor (cruce de calles como
    "Av. Amazonas y Av. Colón" o un punto como "Plaza Foch"). Indica si está fuera de cobertura."""
    return json.dumps(geocodificar(direccion), ensure_ascii=False)
