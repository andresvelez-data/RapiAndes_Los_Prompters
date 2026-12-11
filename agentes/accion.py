"""✍️ Agente de Acción: registra la ruta en registro_rutas.txt con sistema de control.

Datos obligatorios (Política, sección 11): nombre del repartidor, vehículo, lista de pedidos
(código, restaurante y dirección de entrega), orden de paradas, km totales, minutos totales
y pago estimado. Si falta cualquiera, NO se registra y se devuelve qué falta.
"""
import json
from datetime import datetime
from typing import Optional

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from pydantic import BaseModel

from config import REGISTRO
from agentes.rutas import ULTIMA_RUTA, thread_de


def validar_registro(d: dict) -> list[str]:
    faltan = []
    if not (d.get("nombre_repartidor") or "").strip():
        faltan.append("nombre del repartidor")
    if (d.get("vehiculo") or "").strip().lower() not in ("moto", "bicicleta"):
        faltan.append("vehículo (moto o bicicleta)")
    pedidos = d.get("pedidos") or []
    if not pedidos:
        faltan.append("lista de pedidos")
    for p in pedidos:
        for campo, nombre in (("codigo", "código"), ("restaurante", "restaurante de recogida"),
                              ("direccion_entrega", "dirección de entrega")):
            if not p.get(campo):
                faltan.append(f"{p.get('codigo', 'pedido sin código')}: {nombre}")
    if not d.get("orden_paradas"):
        faltan.append("orden de paradas")
    for campo, nombre in (("km_totales", "kilómetros totales"), ("minutos_totales", "minutos totales"),
                          ("pago_estimado", "pago estimado")):
        if d.get(campo) in (None, "", 0):
            faltan.append(nombre)
    return faltan


def registrar(datos: dict) -> dict:
    faltan = validar_registro(datos)
    if faltan:
        return {"registrado": False, "faltan": faltan,
                "mensaje": "La ruta no puede registrarse (Política, sección 11). Pide al usuario: "
                           + ", ".join(faltan)}
    lineas = [
        "=" * 60,
        f"Registro: {datetime.now():%Y-%m-%d %H:%M:%S}",
        f"Repartidor: {datos['nombre_repartidor']} | Vehículo: {datos['vehiculo']}",
        "Pedidos:",
        *[f"  - {p['codigo']}: {p['restaurante']} -> {p['direccion_entrega']}" for p in datos["pedidos"]],
        f"Orden de paradas: {datos['orden_paradas']}",
        f"Km totales: {datos['km_totales']} | Minutos totales: {datos['minutos_totales']} | "
        f"Pago estimado: USD {float(datos['pago_estimado']):.2f}",
    ]
    with open(REGISTRO, "a", encoding="utf-8") as f:
        f.write("\n".join(lineas) + "\n")
    return {"registrado": True, "archivo": REGISTRO.name, "resumen": lineas[1:]}


class PedidoRegistro(BaseModel):
    codigo: Optional[str] = None
    restaurante: Optional[str] = None
    direccion_entrega: Optional[str] = None


@tool
def registrar_ruta(nombre_repartidor: Optional[str] = None, vehiculo: Optional[str] = None,
                   usar_ultima_ruta: bool = True, pedidos: Optional[list[PedidoRegistro]] = None,
                   orden_paradas: Optional[str] = None, km_totales: Optional[float] = None,
                   minutos_totales: Optional[float] = None,
                   pago_estimado: Optional[float] = None,
                   config: RunnableConfig = None) -> str:
    """Registra la ruta asignada en registro_rutas.txt.
    nombre_repartidor: el que dio el usuario (no lo inventes).
    vehiculo: si se omite, se toma el de la ruta calculada en esta conversación.
    Con usar_ultima_ruta=True toma pedidos, orden, km, minutos, pago y vehículo de la última
    ruta calculada en esta conversación. Si falta algo, devuelve la lista de faltantes."""
    if pedidos:
        pedidos = [p.model_dump() if hasattr(p, "model_dump") else dict(p) for p in pedidos]
    datos = {"nombre_repartidor": nombre_repartidor, "vehiculo": vehiculo, "pedidos": pedidos,
             "orden_paradas": orden_paradas, "km_totales": km_totales,
             "minutos_totales": minutos_totales, "pago_estimado": pago_estimado}
    ultima = ULTIMA_RUTA.get(thread_de(config), {})
    if usar_ultima_ruta and ultima.get("ok"):
        datos["vehiculo"] = datos["vehiculo"] or ultima["vehiculo"]
        datos["pedidos"] = datos["pedidos"] or ultima["pedidos"]
        datos["orden_paradas"] = datos["orden_paradas"] or ultima["orden_paradas"]
        datos["km_totales"] = datos["km_totales"] or ultima["km_totales"]
        datos["minutos_totales"] = datos["minutos_totales"] or ultima["minutos_totales"]
        datos["pago_estimado"] = datos["pago_estimado"] or ultima["pago_estimado"]["total"]
    return json.dumps(registrar(datos), ensure_ascii=False)