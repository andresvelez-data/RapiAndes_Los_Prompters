"""Crea las dos colecciones de Chroma (métrica coseno).

  rapiandes_normativa     -> 1 chunk por sección numerada de base_conocimiento/*.txt
  rapiandes_restaurantes  -> 1 chunk por ficha; LATITUD/LONGITUD van en la metadata

Uso:  python ingesta.py            (crea solo si están vacías)
      python ingesta.py --rehacer  (borra y vuelve a crear)
"""
import re
import sys
import time

from langchain_chroma import Chroma
from langchain_core.documents import Document

from config import (CHROMA_DIR, COL_LUGARES, COL_NORMATIVA, DIR_NORMATIVA, check_api_key,
                    get_embeddings)
from agentes.geo import leer_fichas

PATRON_SECCION = re.compile(r"^(\d+)\.\s+([A-ZÁÉÍÓÚÑ ,]+)$", re.M)


def chunks_normativa() -> list[Document]:
    docs = []
    for archivo in sorted(DIR_NORMATIVA.glob("*.txt")):
        texto = archivo.read_text(encoding="utf-8")
        titulo_doc = texto.splitlines()[1].strip().title()  # 2da línea = título del documento
        marcas = list(PATRON_SECCION.finditer(texto))
        for i, m in enumerate(marcas):
            fin = marcas[i + 1].start() if i + 1 < len(marcas) else len(texto)
            cuerpo = texto[m.start():fin].strip()
            docs.append(Document(
                page_content=f"{titulo_doc} — Sección {m.group(1)}. {m.group(2).title()}\n{cuerpo}",
                metadata={"documento": titulo_doc, "archivo": archivo.name,
                          "seccion": int(m.group(1)), "titulo": m.group(2).title()},
            ))
    return docs


def chunks_lugares() -> list[Document]:
    docs = []
    for f in leer_fichas():
        texto = (f"{f['Nombre']}. {f['Tipo']} de categoría {f['Categoría']}. "
                 f"Parroquia {f['Parroquia']}, administración zonal {f['Administración zonal']}. "
                 f"Dirección: {f['Dirección']}.")
        docs.append(Document(page_content=texto, metadata={
            "id": f["ID"], "nombre": f["Nombre"], "parroquia": f["Parroquia"],
            "direccion": f["Dirección"], "lat": f["lat"], "lon": f["lon"]}))
    return docs


def abrir(nombre):
    return Chroma(collection_name=nombre, embedding_function=get_embeddings(),
                  persist_directory=CHROMA_DIR, collection_metadata={"hnsw:space": "cosine"})


def cargar(nombre, docs, rehacer=False, lote=20, pausa=15):
    """Carga por lotes. Capa gratis de Gemini: 100 embeddings por minuto
    -> lotes de 20 cada 15 s = 80 por minuto. Si una carga quedó a medias, la retoma."""
    db = abrir(nombre)
    if rehacer:
        db.delete_collection()
        db = abrir(nombre)
    ids = [f"{nombre}-{j}" for j in range(len(docs))]
    existentes = set(db._collection.get(ids=ids, include=[])["ids"])
    pendientes = [(i, d) for i, d in zip(ids, docs) if i not in existentes]
    if not pendientes:
        print(f"{nombre}: ya tiene {len(existentes)} chunks (usa --rehacer para recrear)")
        return db
    print(f"{nombre}: {len(existentes)} ya cargados, faltan {len(pendientes)}")
    for k in range(0, len(pendientes), lote):
        bloque = pendientes[k:k + lote]
        for intento in range(5):
            try:
                db.add_documents([d for _, d in bloque], ids=[i for i, _ in bloque])
                break
            except Exception as e:  # noqa: BLE001
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    print(f"   límite de la API alcanzado, espero 60 s (intento {intento + 1}/5)...")
                    time.sleep(60)
                else:
                    raise
        else:
            raise SystemExit("La API sigue rechazando. Espera unos minutos y vuelve a correr ingesta.py")
        print(f"   {min(k + lote, len(pendientes))}/{len(pendientes)}")
        if k + lote < len(pendientes):
            time.sleep(pausa)
    print(f"{nombre}: {db._collection.count()} chunks cargados")
    return db


if __name__ == "__main__":
    check_api_key()
    rehacer = "--rehacer" in sys.argv
    norm = chunks_normativa()
    print(f"Secciones encontradas: {len(norm)}")
    for d in norm:
        print(f"  - {d.metadata['archivo']} §{d.metadata['seccion']} {d.metadata['titulo']}")
    cargar(COL_NORMATIVA, norm, rehacer)
    cargar(COL_LUGARES, chunks_lugares(), rehacer)