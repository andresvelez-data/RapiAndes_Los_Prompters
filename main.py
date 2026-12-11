"""Chat por consola con RapiBot.

  python main.py
Comandos: /nuevo (nueva conversación), /tokens (consumo acumulado), /salir
Para subir la comanda escribe la ruta en el mensaje: imagenes/comanda_RA-2041.png
"""
import uuid

from config import check_api_key
from orquestador import crear_orquestador, preguntar

# Precio de referencia por millón de tokens (actualízalo con la tabla vigente de Google)
PRECIO_IN, PRECIO_OUT = 0.25, 1.50   # gemini-3.1-flash-lite (USD por 1M de tokens)


def main():
    check_api_key()
    agente = crear_orquestador()
    thread = str(uuid.uuid4())[:8]
    total = {"input": 0, "output": 0}
    print("🛵 RapiBot (RapiAndes) — escribe /salir para terminar\n")
    while True:
        try:
            msg = input("Tú: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not msg:
            continue
        if msg == "/salir":
            break
        if msg == "/nuevo":
            thread = str(uuid.uuid4())[:8]
            print(f"   (nueva conversación {thread})\n")
            continue
        if msg == "/tokens":
            costo = total["input"] / 1e6 * PRECIO_IN + total["output"] / 1e6 * PRECIO_OUT
            print(f"   tokens in {total['input']} | out {total['output']} | ~USD {costo:.5f}\n")
            continue
        resp, _, tok = preguntar(agente, msg, thread)
        total["input"] += tok["input"]
        total["output"] += tok["output"]
        print(f"\nRapiBot: {resp}\n")


if __name__ == "__main__":
    main()
