"""Comparación obligatoria: fuerza bruta con poda (exacta) vs vecino más cercano (heurística).
No necesita API key.

  python comparacion_rutas.py
Genera salidas/comparacion_rutas.csv y muestra la tabla en consola.
"""
import csv
import random
import time

from agentes.geo import cargar_grafo, leer_fichas
from agentes.rutas import validar
from agentes.rutas_core import Modelo, comparar, etiqueta, matriz_distancias
from config import SALIDAS

ESCENARIO = [
    {"codigo": "RA-2041", "recogida": {"id": "RES-030"}, "entrega": {"direccion": "Av. Amazonas y Av. Colón"},
     "tipo": "caliente", "preparacion_min": 12, "hora_comanda": "12:40"},
    {"codigo": "RA-2042", "recogida": {"id": "RES-031"}, "entrega": {"direccion": "Av. 6 de Diciembre y Av. Eloy Alfaro"}},
    {"codigo": "RA-2043", "recogida": {"id": "RES-018"}, "entrega": {"direccion": "Av. República de El Salvador y Portugal"},
     "tipo": "helada"},
    {"codigo": "RA-2044", "recogida": {"id": "RES-022"}, "entrega": {"direccion": "Av. Shyris y Naciones Unidas"}},
    {"codigo": "RA-2045", "recogida": {"id": "RES-028"}, "entrega": {"direccion": "Av. Orellana y Av. 12 de Octubre"}},
]


def preparar(pedidos, vehiculo="moto", hora="12:45", origen=None):
    errores, _, o, peds, veh = validar(origen or {"descripcion": "Plaza Foch"}, pedidos, vehiculo, hora)
    assert not errores, errores
    G = cargar_grafo()
    puntos = [(o["lat"], o["lon"])] + [(p["recogida"]["lat"], p["recogida"]["lon"]) for p in peds] \
        + [(p["entrega"]["lat"], p["entrega"]["lon"]) for p in peds]
    D, _ = matriz_distancias(G, puntos)
    return Modelo(D, peds, veh, hora)


def aleatorio(n, semilla):
    rnd = random.Random(semilla)
    fichas = [f for f in leer_fichas()]
    elegidas = rnd.sample(fichas, 2 * n)
    peds = []
    for k in range(n):
        r, e = elegidas[k], elegidas[k + n]
        peds.append({"codigo": f"T-{k + 1}", "recogida": {"id": r["ID"]},
                     "entrega": {"direccion": f"cerca de {e['Nombre']}", "lat": e["lat"], "lon": e["lon"]},
                     "tipo": rnd.choice(["caliente", "caliente", "fria", "helada"]),
                     "preparacion_min": rnd.choice([0, 5, 10, 15])})
    return peds


def fila(nombre, modelo):
    t = time.perf_counter()
    c = comparar(modelo)
    n = modelo.n
    return {"caso": nombre, "pedidos": n,
            "exacta_km": c["exacta"]["km"], "heur_km": c["heuristica"]["km"],
            "dif_km_%": c["dif_km_pct"],
            "exacta_seg": round(c["seg_exacta"], 4), "heur_seg": round(c["seg_heuristica"], 5),
            "nodos_dfs": c["nodos_explorados"],
            "exacta_fuera_tiempo": len(c["exacta"]["excedidos"]),
            "heur_fuera_tiempo": len(c["heuristica"]["excedidos"]),
            "orden_exacto": " ".join(etiqueta(i, n) for i in c["exacta"]["orden"][1:]),
            "orden_heur": " ".join(etiqueta(i, n) for i in c["heuristica"]["orden"][1:])}


if __name__ == "__main__":
    filas = [fila("escenario enunciado", preparar(ESCENARIO))]
    for n in (3, 4, 5, 6):
        for s in (1, 2, 3):
            filas.append(fila(f"aleatorio n={n} s={s}", preparar(aleatorio(n, s))))

    cols = ["caso", "pedidos", "exacta_km", "heur_km", "dif_km_%", "exacta_seg", "heur_seg",
            "nodos_dfs", "exacta_fuera_tiempo", "heur_fuera_tiempo"]
    print(" | ".join(cols))
    for f in filas:
        print(" | ".join(str(f[c]) for c in cols))
    print("\nEscenario: exacta ->", filas[0]["orden_exacto"])
    print("           heurística ->", filas[0]["orden_heur"])
    with open(SALIDAS / "comparacion_rutas.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)
    print(f"\nGuardado en {SALIDAS / 'comparacion_rutas.csv'}")
