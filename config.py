"""Configuración común del proyecto RapiAndes (Los Prompters)."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

BASE = Path(__file__).parent
DIR_NORMATIVA = BASE / "base_conocimiento"
FICHAS = BASE / "datos_mapa" / "fichas_restaurantes_centro_norte.txt"
GRAFO = BASE / "datos_mapa" / "grafo_rapiandes_drive.graphml"
CHROMA_DIR = str(BASE / "chroma_db")
SALIDAS = BASE / "salidas"
SALIDAS.mkdir(exist_ok=True)
REGISTRO = BASE / "registro_rutas.txt"

COL_NORMATIVA = "rapiandes_normativa"
COL_LUGARES = "rapiandes_restaurantes"

MODELO_LLM = "gemini-3.1-flash-lite"
MODELO_EMB = "gemini-embedding-2-preview"

TOP_K_NORMATIVA = 3      # ver experimentos_topk.py
TOP_K_LUGARES = 4
UMBRAL_NORMATIVA = 0.45  # similitud coseno mínima para considerar que hay contexto
DELTA_AMBIGUO = 0.03     # si top1 - top2 < DELTA -> se pregunta cuál es

# Reglas de la política (sección 2, 3, 5, 7 y 8). Se usan dentro de la tool de rutas.
PARROQUIAS_COBERTURA = {"mariscal sucre", "iñaquito", "belisario quevedo", "rumipamba"}
CAPACIDAD = {"moto": 3, "bicicleta": 2}
TIEMPO_MAX = {"caliente": 30, "fria": 45, "helada": 20}
MIN_POR_PARADA = 3
PAGO_POR_PEDIDO = 1.50
PAGO_POR_KM_CARGADO = 0.35
BONO_RAPIDO = 1.00


def get_llm():
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(model=MODELO_LLM, temperature=0)


def get_embeddings():
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    return GoogleGenerativeAIEmbeddings(model=MODELO_EMB)


def check_api_key():
    if not os.getenv("GOOGLE_API_KEY"):
        raise SystemExit("Falta GOOGLE_API_KEY. Créala en .env (ver .env.example).")
