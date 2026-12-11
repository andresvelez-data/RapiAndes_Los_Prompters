"""Experimentos de los requisitos de clase (necesitan GOOGLE_API_KEY e ingesta hecha).

  python experimentos.py tokens   -> Clase 1: por qué no se manda todo al LLM
  python experimentos.py topk     -> Clase 5: top_k = 1, 3, 5 en normativa y lugares
  python experimentos.py fallos   -> Clase 4: fallos de la búsqueda semántica y mitigación
  python experimentos.py geocode  -> direcciones: cruce en el grafo vs ox.geocode (sin API key)
"""
import sys
import time

from config import FICHAS, GRAFO, DIR_NORMATIVA, check_api_key, get_llm


def contar(texto: str) -> tuple[int, str]:
    try:
        return get_llm().get_num_tokens(texto), "API Gemini"
    except Exception:  # noqa: BLE001
        return len(texto) // 4, "aprox. caracteres/4"


def exp_tokens():
    fichas = FICHAS.read_text(encoding="utf-8")
    normativa = "\n".join(p.read_text(encoding="utf-8") for p in DIR_NORMATIVA.glob("*.txt"))
    grafo_chars = GRAFO.stat().st_size
    t_f, m1 = contar(fichas)
    t_n, m2 = contar(normativa)
    t_g = grafo_chars // 4
    una_ficha = fichas.split("---\n")[5]
    t_1, _ = contar(una_ficha)
    print(f"Fichas (120 restaurantes): {t_f:,} tokens ({m1})")
    print(f"Una ficha:                {t_1:,} tokens -> con top_k=4 se envían ~{4 * t_1:,}")
    print(f"Normativa completa:       {t_n:,} tokens ({m2})")
    print(f"Grafo .graphml:           ~{t_g:,} tokens (aprox. {grafo_chars / 1e6:.1f} MB / 4)")
    print("\nConclusión: el grafo no cabe ni en una ventana de 1M de tokens y además el LLM no")
    print("calcula Dijkstra; las fichas sí caben, pero mandarlas en cada turno multiplica el costo.")


PREGUNTAS = [  # (pregunta, documento esperado, sección esperada)
    ("¿Cuántos pedidos puedo llevar a la vez en moto?", "01_", 3),
    ("¿Qué hago si el cliente no contesta?", "01_", 9),
    ("¿Cuánto tiempo máximo para un postre helado?", "01_", 5),
    ("¿Cuánto me pagan por kilómetro?", "01_", 8),
    ("¿Puedo entrar en moto al Parque La Carolina?", "02_", 3),
    ("¿Qué datos necesito para registrar una ruta?", "01_", 11),
    ("¿A qué hora empieza el turno de cena?", "02_", 2),
    ("¿Qué hago si me roban?", "02_", 7),
]


def exp_topk():
    from agentes.normativa import recuperar
    from agentes.lugares import semantica
    print("NORMATIVA — ¿la sección correcta aparece en los k recuperados?")
    for k in (1, 3, 5):
        aciertos, sims = 0, []
        for q, doc, sec in PREGUNTAS:
            pares = recuperar(q, k)
            sims.append(pares[0][1])
            if any(d.metadata["archivo"].startswith(doc) and d.metadata["seccion"] == sec for d, _ in pares):
                aciertos += 1
            time.sleep(0.5)
        print(f"  top_k={k}: {aciertos}/{len(PREGUNTAS)} aciertos | similitud top1 media {sum(sims) / len(sims):.3f}")

    print("\nLUGARES — descripciones sin nombre exacto")
    consultas = [("la marisquería de la Amazonas", "RES-002"), ("pizzería de la Jerónimo Carrión", "RES-031"),
                 ("crepería de La Rábida", "RES-018"), ("restaurante árabe de la Reina Victoria", "RES-006")]
    for k in (1, 4, 8):
        ok = sum(any(m["id"] == esp for m, _ in semantica(q, k)) for q, esp in consultas)
        print(f"  top_k={k}: {ok}/{len(consultas)} con el restaurante correcto entre los resultados")


def exp_fallos():
    from agentes.lugares import buscar, semantica
    casos = ["Crepes and Wafles", "mcdonals", "el ornero", "Dominos", "pizza planeta", "los motes"]
    print("consulta | solo semántica (top1, sim) | con mitigación (nombre aproximado + semántica)")
    for q in casos:
        top = semantica(q, 3)[0]
        r = buscar(q)
        if r["estado"] == "ENCONTRADO":
            mit = f"{r['lugar']['nombre']} ({r['lugar']['metodo']})"
        elif r["estado"] == "AMBIGUO":
            mit = "AMBIGUO: " + ", ".join(o["nombre"] for o in r["opciones"])
        else:
            mit = "NO_ENCONTRADO"
        print(f"{q} | {top[0]['nombre']} ({top[1]}) | {mit}")
        time.sleep(0.5)


DIRECCIONES = [  # entregas del escenario + casos difíciles
    "Av. Amazonas y Av. Colón",
    "Av. 6 de Diciembre y Av. Eloy Alfaro",
    "Av. República de El Salvador y Portugal",
    "Av. Shyris y Naciones Unidas",
    "Av. Orellana y Av. 12 de Octubre",
    "Amazonas y Colon",                      # sin tildes ni "Av."
    "Av. 6 de Diciembre y Av. 6 de Diciembre",  # cruce imposible
    "Av. Naciones Unidas y Shyris",          # calles en orden inverso
    "Calle Inventada y Av. Amazonas",        # calle que no existe
    "Av. Interoceánica y Pampite",           # Cumbayá, fuera de cobertura
]


def exp_geocode():
    """Compara el cruce en el grafo (offline) con ox.geocode (Nominatim, necesita internet)."""
    import csv
    import osmnx as ox
    from agentes.geo import cruce_en_grafo, haversine_m
    from config import SALIDAS
    filas = []
    print("dirección | cruce en grafo | ox.geocode | diferencia (m)")
    for d in DIRECCIONES:
        a, b = d.split(" y ", 1)
        g = cruce_en_grafo(a, b)
        try:
            n = ox.geocode(f"{d}, Quito, Ecuador")
            nom = f"{n[0]:.6f}, {n[1]:.6f}"
        except Exception as e:  # noqa: BLE001
            n, nom = None, f"FALLA ({type(e).__name__})"
        graf = f"{g[0]:.6f}, {g[1]:.6f}" if g else "no encontrado"
        dif = round(haversine_m(g[0], g[1], n[0], n[1])) if g and n else ""
        print(f"{d} | {graf} | {nom} | {dif}")
        filas.append({"direccion": d, "grafo": graf, "ox_geocode": nom, "diferencia_m": dif})
        time.sleep(1.1)  # política de uso de Nominatim: 1 petición por segundo
    with open(SALIDAS / "geocodificacion.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)
    print(f"\nGuardado en {SALIDAS / 'geocodificacion.csv'}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "geocode":
        exp_geocode()   # no necesita API key de Gemini
        sys.exit()
    check_api_key()
    {"tokens": exp_tokens, "topk": exp_topk, "fallos": exp_fallos}.get(
        sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__))()
