"""Corre el escenario de prueba del enunciado y los 5 casos de control (para el video).

  python demo_escenario.py            -> todo
  python demo_escenario.py escenario  -> solo el escenario principal
  python demo_escenario.py control    -> solo los casos de control
"""
import sys
import time

from config import check_api_key
from orquestador import crear_orquestador, preguntar

ESCENARIO = [
    "Estoy en la Plaza Foch en moto, son las 12:45. Te subo la comanda: imagenes/comanda_RA-2041.png. "
    "Además tengo: RA-2042 en Pizza Planet para la Av. 6 de Diciembre y Av. Eloy Alfaro; "
    "RA-2043 en Crepes & Waffles, un postre helado para la Av. República de El Salvador y Portugal; "
    "RA-2044 en El Hornero para la Av. Shyris y Naciones Unidas; "
    "RA-2045 en Los Ceviches De La 10 para la Av. Orellana y Av. 12 de Octubre.",
    "Perfecto. Registra la ruta a nombre de Andrés Vélez.",
]

CONTROL = [
    ("1 · normativa con cita", "c1", ["¿Qué hago si el cliente no contesta?"]),
    ("2 · sin respuesta", "c2", ["¿Cuánto cobra el restaurante por el envío?"]),
    ("3 · lugar ambiguo", "c3", ["Tengo que recoger el pedido RA-2050 en el Mc Donald's."]),
    ("4 · fuera de cobertura", "c4", [
        "Estoy en la Plaza Foch en moto, son las 13:00. RA-2060 en Pizza Planet, caliente, "
        "para entregar en Cumbayá, Av. Interoceánica y Pampite."]),
    ("5 · registro sin vehículo", "c5", [
        "Registra mi ruta: soy Carla Pérez, pedido RA-2070 de El Hornero a Av. Amazonas y Av. Colón, "
        "orden R1 → E1, 1.2 km, 9 minutos, pago 1.92 dólares."]),
]


def correr(agente, mensajes, thread):
    for m in mensajes:
        print(f"\n👤 Usuario: {m}")
        resp, _, _ = preguntar(agente, m, thread)
        print(f"🤖 RapiBot: {resp}")
        time.sleep(2)  # para no chocar con el límite de peticiones de la API gratis


if __name__ == "__main__":
    check_api_key()
    agente = crear_orquestador()
    modo = sys.argv[1] if len(sys.argv) > 1 else "todo"
    if modo in ("todo", "escenario"):
        print("=" * 70, "\nESCENARIO DE PRUEBA\n" + "=" * 70)
        correr(agente, ESCENARIO, "escenario")
        print("\n🗺️  Mapa: salidas/mapa_ruta.html  |  Registro: registro_rutas.txt")
    if modo in ("todo", "control"):
        for titulo, thread, msgs in CONTROL:
            print("\n" + "=" * 70, f"\nCASO DE CONTROL {titulo}\n" + "=" * 70)
            correr(agente, msgs, thread)
