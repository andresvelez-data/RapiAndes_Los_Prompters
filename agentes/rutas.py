"""🗺️ Agente/tool de Rutas: valida los datos (sistema de control), arma la matriz con Dijkstra,
resuelve el orden óptimo (fuerza bruta con poda) y lo compara con la heurística."""
import json
from datetime import datetime
from typing import Optional

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from config import CAPACIDAD, PARROQUIAS_COBERTURA, SALIDAS
from agentes.geo import cargar_grafo, en_cobertura, fichas_por_id, geocodificar, normalizar
from agentes.rutas_core import Modelo, comparar, dibujar_mapa, etiqueta, matriz_distancias

ULTIMA_RUTA = {}   # thread_id -> última ruta de esa conversación (la usa el agente de acción)


def thread_de(config) -> str:
    return ((config or {}).get("configurable") or {}).get("thread_id", "default")

TIPOS = {"caliente": "caliente", "fria": "fria", "frio": "fria", "bebida": "fria",
         "bebidas": "fria", "helada": "helada", "helado": "helada", "postre helado": "helada"}


def _tipo(valor):
    if not valor:
        return None
    return TIPOS.get(normalizar(valor).strip())


def _min_listo(p, hora_inicio):
    """Minutos desde hora_inicio hasta que el pedido está listo."""
    prep = float(p.get("preparacion_min") or 0)
    if p.get("hora_comanda"):
        t0 = datetime.strptime(hora_inicio, "%H:%M")
        tc = datetime.strptime(p["hora_comanda"], "%H:%M")
        return max(0.0, (tc - t0).total_seconds() / 60 + prep)
    return prep


def validar(origen, pedidos, vehiculo, hora_inicio):
    """Sistema de control. Devuelve (errores, supuestos, origen_ok, pedidos_ok)."""
    errores, supuestos, limpios = [], [], []
    vehiculo = normalizar(vehiculo or "").strip()
    if vehiculo in ("bici", "bicicleta"):
        vehiculo = "bicicleta"
    if vehiculo not in CAPACIDAD:
        errores.append("vehículo (moto o bicicleta)")
    try:
        datetime.strptime(hora_inicio or "", "%H:%M")
    except ValueError:
        errores.append("hora de inicio en formato HH:MM")

    # origen
    o = origen or {}
    if "lat" not in o or "lon" not in o:
        if o.get("descripcion") or o.get("direccion"):
            g = geocodificar(o.get("descripcion") or o.get("direccion"))
            if g["ok"]:
                o = {"nombre": o.get("descripcion") or o.get("direccion"), "lat": g["lat"], "lon": g["lon"]}
            else:
                errores.append(f"ubicación del repartidor: {g['mensaje']}")
        else:
            errores.append("ubicación actual del repartidor")

    if not pedidos:
        errores.append("lista de pedidos")
    codigos = set()
    for i, p in enumerate(pedidos or [], start=1):
        cod = p.get("codigo") or f"pedido #{i}"
        if not p.get("codigo"):
            errores.append(f"{cod}: código del pedido")
        if cod in codigos:
            errores.append(f"{cod}: código repetido")
        codigos.add(cod)

        # recogida
        r = p.get("recogida") or {}
        if r.get("id"):
            f = fichas_por_id().get(r["id"])
            if not f:
                errores.append(f"{cod}: el restaurante {r['id']} no existe en las fichas")
                continue
            if normalizar(f["Parroquia"]).strip() not in {normalizar(x).strip() for x in PARROQUIAS_COBERTURA}:
                errores.append(f"{cod}: el restaurante está fuera de cobertura (Política, sección 2)")
            r = {"id": f["ID"], "nombre": f["Nombre"], "lat": f["lat"], "lon": f["lon"]}
        elif "lat" in r and "lon" in r:
            r.setdefault("nombre", "restaurante")
            if not en_cobertura(r["lat"], r["lon"]):
                errores.append(f"{cod}: la recogida está fuera de cobertura (Política, sección 2)")
        else:
            errores.append(f"{cod}: restaurante de recogida (usa buscar_restaurante para obtener su ID)")
            continue

        # entrega
        e = p.get("entrega") or {}
        if isinstance(e, str):
            e = {"direccion": e}
        if not e.get("direccion"):
            errores.append(f"{cod}: dirección de entrega (Política, sección 10)")
            continue
        if "lat" not in e or "lon" not in e:
            g = geocodificar(e["direccion"])
            if not g["ok"]:
                errores.append(f"{cod}: {g['mensaje']}")
                continue
            e = {"direccion": e["direccion"], "lat": g["lat"], "lon": g["lon"]}
        elif not en_cobertura(e["lat"], e["lon"]):
            errores.append(f"{cod}: la entrega está fuera de cobertura (Política, sección 2)")
            continue

        tipo = _tipo(p.get("tipo"))
        if p.get("tipo") and not tipo:
            errores.append(f"{cod}: tipo de comida '{p['tipo']}' no válido (caliente, fria o helada)")
            continue
        if not tipo:
            tipo = "caliente"
            supuestos.append(f"{cod}: no se indicó el tipo, se asumió comida caliente (30 min)")
        if p.get("preparacion_min") in (None, "") and not p.get("hora_comanda"):
            supuestos.append(f"{cod}: sin tiempo de preparación, se asumió que ya está listo")
        listo = _min_listo(p, hora_inicio) if "hora de inicio en formato HH:MM" not in errores else 0
        limpios.append({"codigo": cod, "recogida": r, "entrega": e, "tipo": tipo,
                        "preparacion_min": listo})
    return errores, supuestos, o, limpios, vehiculo


def calcular(origen, pedidos, vehiculo, hora_inicio, lluvia=False, thread="default"):
    errores, supuestos, o, peds, veh = validar(origen, pedidos, vehiculo, hora_inicio)
    if errores:
        return {"ok": False, "faltan_o_rechazados": errores}

    G = cargar_grafo()
    puntos = [(o["lat"], o["lon"])] + [(p["recogida"]["lat"], p["recogida"]["lon"]) for p in peds] \
        + [(p["entrega"]["lat"], p["entrega"]["lon"]) for p in peds]
    D, nodos = matriz_distancias(G, puntos)
    cap = 2 if lluvia else CAPACIDAD[veh]
    modelo = Modelo(D, peds, veh, hora_inicio, capacidad=cap)
    comp = comparar(modelo)
    r = comp["exacta"]
    n = len(peds)
    mapa = dibujar_mapa(G, nodos, puntos, r["orden"], modelo, SALIDAS / "mapa_ruta.html")

    res = {
        "ok": True,
        "vehiculo": veh, "capacidad_mochila": cap, "hora_inicio": hora_inicio,
        "orden_paradas": " → ".join(etiqueta(i, n) for i in r["orden"][1:]),
        "detalle_paradas": r["eventos"],
        "km_totales": r["km"], "km_con_pedido": r["km_cargado"],
        "minutos_totales": r["minutos"], "minutos_espera": r["espera_min"], "hora_fin": r["hora_fin"],
        "max_pedidos_en_mochila": r["max_en_mochila"],
        "entregas": r["pedidos"],
        "pago_estimado": r["pago"],
        "pedidos_fuera_de_tiempo": r["excedidos"],
        "aviso_soporte": (f"Con ningún orden posible se cumple el tiempo máximo de {', '.join(r['excedidos'])}. "
                          "Debe avisar a soporte para reasignar (Política, sección 5).") if r["excedidos"] else None,
        "supuestos": supuestos,
        "comparacion": {
            "exacta_km": r["km"], "heuristica_km": comp["heuristica"]["km"],
            "heuristica_orden": " → ".join(etiqueta(i, n) for i in comp["heuristica"]["orden"][1:]),
            "heuristica_fuera_de_tiempo": comp["heuristica"]["excedidos"],
            "dif_km_pct": comp["dif_km_pct"],
            "seg_exacta": round(comp["seg_exacta"], 3), "seg_heuristica": round(comp["seg_heuristica"], 5),
            "nodos_explorados_dfs": comp["nodos_explorados"],
        },
        "mapa_html": mapa,
        "leyenda": {f"R{k + 1}/E{k + 1}": f"{p['codigo']}: {p['recogida']['nombre']} → {p['entrega']['direccion']}"
                    for k, p in enumerate(peds)},
    }
    ULTIMA_RUTA[thread] = res | {"pedidos": [{"codigo": p["codigo"], "restaurante": p["recogida"]["nombre"],
                                              "direccion_entrega": p["entrega"]["direccion"]} for p in peds]}
    return res


class Pedido(BaseModel):
    """Esquema plano (Gemini marca como obligatorios los campos de objetos anidados)."""
    codigo: Optional[str] = Field(None, description="Código del pedido, ej. RA-2041")
    restaurante_id: Optional[str] = Field(None, description="ID devuelto por buscar_restaurante, ej. RES-030")
    direccion_entrega: Optional[str] = Field(None, description="Cruce de calles, ej. 'Av. Amazonas y Av. Colón'")
    tipo: Optional[str] = Field(None, description="caliente, fria o helada")
    preparacion_min: Optional[float] = Field(None, description="Minutos de preparación de la comanda")
    hora_comanda: Optional[str] = Field(None, description="Hora de la comanda HH:MM, si la trae")


def _a_dict(x):
    if x is None:
        return {}
    if hasattr(x, "model_dump"):
        return x.model_dump(exclude_none=True)
    return dict(x)


@tool
def calcular_ruta_reparto(origen: str, pedidos: list[Pedido], vehiculo: str = "",
                          hora_inicio: str = "", lluvia: bool = False,
                          config: RunnableConfig = None) -> str:
    """Calcula el orden óptimo de recogidas y entregas (R1..Rn, E1..En), los km, los minutos,
    la hora de entrega de cada pedido y el pago estimado. SIEMPRE usa esta tool para rutas.
    origen: dónde está el repartidor ("Plaza Foch" o un cruce de calles).
    vehiculo: "moto" o "bicicleta". hora_inicio: "HH:MM". lluvia: True si hay lluvia fuerte.
    En cada pedido usa restaurante_id con el ID que dio buscar_restaurante.
    Si faltan datos o algo está fuera de cobertura, devuelve la lista de lo que falta."""
    try:
        peds = []
        for p in pedidos or []:
            d = _a_dict(p)
            peds.append({
                "codigo": d.get("codigo"),
                "recogida": {"id": d["restaurante_id"]} if d.get("restaurante_id") else {},
                "entrega": {"direccion": d["direccion_entrega"]} if d.get("direccion_entrega") else {},
                "tipo": d.get("tipo"), "preparacion_min": d.get("preparacion_min"),
                "hora_comanda": d.get("hora_comanda")})
        res = calcular({"descripcion": origen} if origen else {}, peds, vehiculo, hora_inicio, lluvia,
                       thread=thread_de(config))
    except Exception as e:  # noqa: BLE001
        res = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    return json.dumps(res, ensure_ascii=False)