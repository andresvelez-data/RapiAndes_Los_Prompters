"""Núcleo de la tool de rutas: Pickup and Delivery con precedencia.

Índices de las paradas:  0 = origen del repartidor
                         1..n = recogidas (R1..Rn)
                         n+1..2n = entregas (E1..En)   -> la entrega del pedido k es k+n

Restricciones (Política RapiAndes):
  - recoger antes de entregar (sección 4)
  - máximo de pedidos en la mochila: moto 3, bicicleta 2 (sección 3)
  - tiempo máximo desde que se recoge hasta que se entrega por tipo (sección 5)
  - no llegar antes de que el pedido esté listo; si llega antes, espera (sección 6)
  - velocidades y 3 min por parada (sección 7); pago (sección 8)
"""
import time
from datetime import datetime, timedelta

import folium
import networkx as nx
import osmnx as ox

from config import (BONO_RAPIDO, CAPACIDAD, MIN_POR_PARADA, PAGO_POR_KM_CARGADO,
                    PAGO_POR_PEDIDO, TIEMPO_MAX)

INF = float("inf")


# ---------------------------------------------------------------- matriz de distancias
def matriz_distancias(G, puntos):
    """puntos: lista de (lat, lon). Devuelve matriz D en metros (grafo dirigido) y los nodos."""
    lats = [p[0] for p in puntos]
    lons = [p[1] for p in puntos]
    nodos = list(ox.distance.nearest_nodes(G, X=lons, Y=lats))
    D = []
    for origen in nodos:
        dist = nx.single_source_dijkstra_path_length(G, origen, weight="length")
        D.append([dist.get(dest, INF) for dest in nodos])
    return D, nodos


# ---------------------------------------------------------------- modelo de tiempo
class Modelo:
    def __init__(self, D, pedidos, vehiculo, hora_inicio, capacidad=None):
        self.D = D
        self.n = len(pedidos)
        self.pedidos = pedidos
        self.vehiculo = vehiculo
        self.cap = capacidad or CAPACIDAD[vehiculo]
        self.t0 = datetime.strptime(hora_inicio, "%H:%M")
        self.listo = [p.get("preparacion_min", 0) or 0 for p in pedidos]
        self.tmax = [TIEMPO_MAX[p["tipo"]] for p in pedidos]

    def velocidad(self, t_min):
        """km/h según vehículo y hora del reloj (Política 7)."""
        if self.vehiculo == "bicicleta":
            return 14
        reloj = self.t0 + timedelta(minutes=t_min)
        hm = reloj.hour * 60 + reloj.minute
        return 15 if 17 * 60 <= hm < 19 * 60 + 30 else 22

    def viaje(self, i, j, t):
        d = self.D[i][j]
        return d, d / 1000 / self.velocidad(t) * 60

    def hora(self, t_min):
        return (self.t0 + timedelta(minutes=t_min)).strftime("%H:%M")


def simular(modelo: Modelo, orden):
    """Recorre un orden (empieza en 0) y devuelve el detalle completo."""
    n = modelo.n
    t, km, km_cargado = 0.0, 0.0, 0.0
    recogido, entregado = {}, {}
    a_bordo = set()
    eventos, max_carga, espera_total = [], 0, 0.0
    for a, b in zip(orden, orden[1:]):
        d, mins = modelo.viaje(a, b, t)
        km += d / 1000
        if a_bordo:
            km_cargado += d / 1000
        llegada = t + mins
        if b <= n:  # recogida
            k = b - 1
            espera = max(0.0, modelo.listo[k] - llegada)
            espera_total += espera
            recogido[k] = llegada + espera
            a_bordo.add(k)
            t = recogido[k] + MIN_POR_PARADA
            eventos.append({"parada": f"R{b}", "codigo": modelo.pedidos[k]["codigo"],
                            "lugar": modelo.pedidos[k]["recogida"]["nombre"],
                            "llegada": modelo.hora(llegada), "espera_min": round(espera, 1)})
        else:      # entrega
            k = b - n - 1
            entregado[k] = llegada
            a_bordo.discard(k)
            t = llegada + MIN_POR_PARADA
            eventos.append({"parada": f"E{k + 1}", "codigo": modelo.pedidos[k]["codigo"],
                            "lugar": modelo.pedidos[k]["entrega"]["direccion"],
                            "llegada": modelo.hora(llegada),
                            "min_desde_recogida": round(llegada - recogido[k], 1),
                            "limite_min": modelo.tmax[k]})
        max_carga = max(max_carga, len(a_bordo))

    detalle_pedidos, bonos, excedidos = [], 0, []
    for k, p in enumerate(modelo.pedidos):
        dur = entregado[k] - recogido[k]
        bono = dur < modelo.tmax[k] / 2
        bonos += bono
        if dur > modelo.tmax[k] + 1e-9:
            excedidos.append(p["codigo"])
        detalle_pedidos.append({"codigo": p["codigo"], "tipo": p["tipo"],
                                "recogido": modelo.hora(recogido[k]),
                                "entregado": modelo.hora(entregado[k]),
                                "minuto_entrega": round(entregado[k], 1),
                                "min_en_mochila": round(dur, 1), "limite_min": modelo.tmax[k],
                                "cumple": dur <= modelo.tmax[k] + 1e-9, "bono": bono})
    pago = n * PAGO_POR_PEDIDO + km_cargado * PAGO_POR_KM_CARGADO + bonos * BONO_RAPIDO
    return {"orden": orden, "km": round(km, 2), "km_cargado": round(km_cargado, 2),
            "minutos": round(t, 1), "espera_min": round(espera_total, 1),
            "hora_fin": modelo.hora(t), "max_en_mochila": max_carga,
            "pedidos": detalle_pedidos, "excedidos": excedidos, "eventos": eventos,
            "pago": {"por_pedidos": round(n * PAGO_POR_PEDIDO, 2),
                     "por_km_cargado": round(km_cargado * PAGO_POR_KM_CARGADO, 2),
                     "bonos": bonos * BONO_RAPIDO,
                     "total": round(pago, 2)}}


def _candidatos(n, visitados, a_bordo, cap):
    c = []
    if len(a_bordo) < cap:
        c += [k + 1 for k in range(n) if (k + 1) not in visitados]
    c += [k + n + 1 for k in a_bordo]
    return c


# ---------------------------------------------------------------- 1) fuerza bruta con poda
def fuerza_bruta(modelo: Modelo, estricto=True):
    """DFS exacto. estricto=True: descarta órdenes que violan el tiempo máximo.
    estricto=False: minimiza (minutos de exceso, km) -> se usa si no hay orden factible."""
    n, cap = modelo.n, modelo.cap
    mejor = {"costo": (INF, INF), "orden": None}
    stats = {"nodos": 0, "hojas": 0}

    def dfs(actual, t, metros, exceso, orden, visitados, a_bordo, recogido):
        stats["nodos"] += 1
        if (exceso, metros) >= mejor["costo"]:
            return  # poda por cota
        if len(orden) == 2 * n + 1:
            stats["hojas"] += 1
            mejor["costo"], mejor["orden"] = (exceso, metros), orden[:]
            return
        for nxt in _candidatos(n, visitados, a_bordo, cap):
            d, mins = modelo.viaje(actual, nxt, t)
            if d == INF:
                continue
            llegada = t + mins
            if nxt <= n:
                k = nxt - 1
                rec = max(llegada, modelo.listo[k])
                # poda: si algún pedido ya a bordo no llega a tiempo ni yendo directo después
                if estricto and any(rec + MIN_POR_PARADA - recogido[j] > modelo.tmax[j] for j in a_bordo):
                    continue
                visitados.add(nxt); a_bordo.add(k); recogido[k] = rec; orden.append(nxt)
                dfs(nxt, rec + MIN_POR_PARADA, metros + d, exceso, orden, visitados, a_bordo, recogido)
                orden.pop(); a_bordo.discard(k); visitados.discard(nxt); del recogido[k]
            else:
                k = nxt - n - 1
                dur = llegada - recogido[k]
                extra = max(0.0, dur - modelo.tmax[k])
                if estricto and extra > 1e-9:
                    continue
                visitados.add(nxt); a_bordo.discard(k); orden.append(nxt)
                dfs(nxt, llegada + MIN_POR_PARADA, metros + d, exceso + extra, orden, visitados, a_bordo, recogido)
                orden.pop(); a_bordo.add(k); visitados.discard(nxt)

    dfs(0, 0.0, 0.0, 0.0, [0], set(), set(), {})
    return mejor["orden"], stats


# ---------------------------------------------------------------- 2) heurística
def vecino_mas_cercano(modelo: Modelo):
    """Vecino más cercano con precedencia y capacidad. Prefiere los movimientos que no
    hacen perder el tiempo máximo de ningún pedido; si no hay, toma el más cercano."""
    n, cap = modelo.n, modelo.cap
    orden, visitados, a_bordo, recogido = [0], set(), set(), {}
    actual, t = 0, 0.0
    while len(orden) < 2 * n + 1:
        opciones = []
        for nxt in _candidatos(n, visitados, a_bordo, cap):
            d, mins = modelo.viaje(actual, nxt, t)
            llegada = t + mins
            if nxt <= n:
                rec = max(llegada, modelo.listo[nxt - 1])
                ok = all(rec + MIN_POR_PARADA - recogido[j] <= modelo.tmax[j] for j in a_bordo)
            else:
                k = nxt - n - 1
                ok = llegada - recogido[k] <= modelo.tmax[k]
            opciones.append((not ok, d, nxt, llegada))
        _, d, nxt, llegada = min(opciones)
        if nxt <= n:
            k = nxt - 1
            recogido[k] = max(llegada, modelo.listo[k])
            a_bordo.add(k)
            t = recogido[k] + MIN_POR_PARADA
        else:
            a_bordo.discard(nxt - n - 1)
            t = llegada + MIN_POR_PARADA
        visitados.add(nxt); orden.append(nxt); actual = nxt
    return orden


def comparar(modelo: Modelo):
    t = time.perf_counter()
    o1, stats = fuerza_bruta(modelo, estricto=True)
    if o1 is None:
        o1, stats = fuerza_bruta(modelo, estricto=False)
    t1 = time.perf_counter() - t
    t = time.perf_counter()
    o2 = vecino_mas_cercano(modelo)
    t2 = time.perf_counter() - t
    r1, r2 = simular(modelo, o1), simular(modelo, o2)
    return {"exacta": r1, "heuristica": r2, "seg_exacta": t1, "seg_heuristica": t2,
            "nodos_explorados": stats["nodos"],
            "dif_km_pct": round(100 * (r2["km"] - r1["km"]) / r1["km"], 1) if r1["km"] else 0.0}


def etiqueta(idx, n):
    if idx == 0:
        return "Inicio"
    return f"R{idx}" if idx <= n else f"E{idx - n}"


# ---------------------------------------------------------------- mapa folium
def dibujar_mapa(G, nodos, puntos, orden, modelo, ruta_html):
    n = modelo.n
    # Fondo de Esri (gratis, sin API key). Los tiles de tile.openstreetmap.org devuelven
    # 403 "Access blocked" cuando el HTML se abre desde el disco (file://), y CARTO ya pide key.
    m = folium.Map(location=list(puntos[0]), zoom_start=14, tiles="Esri.WorldStreetMap")
    linea = []
    for a, b in zip(orden, orden[1:]):
        try:
            camino = nx.shortest_path(G, nodos[a], nodos[b], weight="length")
            linea += [(G.nodes[x]["y"], G.nodes[x]["x"]) for x in camino]
        except nx.NetworkXNoPath:
            linea += [puntos[a], puntos[b]]
    folium.PolyLine(linea, weight=5, color="#1d4ed8", opacity=0.8).add_to(m)

    folium.Marker(list(puntos[0]), tooltip="Inicio del repartidor",
                  icon=folium.Icon(color="black", icon="motorcycle", prefix="fa")).add_to(m)
    for paso, idx in enumerate(orden[1:], start=1):
        es_r = idx <= n
        k = idx - 1 if es_r else idx - n - 1
        p = modelo.pedidos[k]
        color = "#16a34a" if es_r else "#dc2626"
        texto = (f"{paso}. {etiqueta(idx, n)} · {p['codigo']}<br>"
                 + (p["recogida"]["nombre"] if es_r else p["entrega"]["direccion"]))
        folium.Marker(
            list(puntos[idx]), tooltip=texto, popup=texto,
            icon=folium.DivIcon(html=f"<div style='background:{color};color:white;border-radius:50%;"
                                     f"width:26px;height:26px;line-height:26px;text-align:center;"
                                     f"font-weight:bold;border:2px solid white'>{paso}</div>"),
        ).add_to(m)
    leyenda = ("<div style='position:fixed;bottom:20px;left:20px;z-index:999;background:white;"
               "padding:8px;border-radius:6px;font-size:13px'>"
               "<b>RapiAndes</b><br><span style='color:#16a34a'>●</span> Recogida "
               "<span style='color:#dc2626'>●</span> Entrega</div>")
    m.get_root().html.add_child(folium.Element(leyenda))
    m.fit_bounds([list(p) for p in puntos], padding=(30, 30))  # encuadra todas las paradas
    m.save(str(ruta_html))
    return str(ruta_html)
