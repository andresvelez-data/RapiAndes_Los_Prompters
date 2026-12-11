"""🖼️ Agente Multimodal: lee la foto de la comanda con Gemini (visión) y devuelve JSON."""
import base64
import json
import mimetypes
import re
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

from config import BASE, get_llm

CAMPOS_OBLIGATORIOS = ["codigo", "restaurante", "tipo", "preparacion_min", "direccion_entrega"]

PROMPT_COMANDA = """# Rol
Eres un lector de comandas de reparto de RapiAndes.

# Tarea
Extrae los datos de la comanda de la imagen.

# Formato
Responde SOLO un JSON válido, sin texto extra ni ```:
{"codigo": str, "fecha": "DD/MM/AAAA", "hora_comanda": "HH:MM", "restaurante": str,
 "productos": [str], "tipo": "caliente" | "fria" | "helada", "preparacion_min": int,
 "direccion_entrega": str, "referencia": str, "cliente": str, "telefono": str, "pago": str}

# Restricciones
- Copia los textos tal como aparecen. Si un campo no se ve, pon null (no lo inventes).
- "tipo" en minúsculas y sin tilde. "preparacion_min" solo el número.

# Ejemplo (Few Shot)
Comanda: "Pedido: RA-1001 | Fecha: 02/12/2026 19:05 | Restaurante: Pizza Hut |
2 x Pizza mediana | Tipo: CALIENTE | Preparación: 15 min | Entregar en: Av. América y
Av. Mariana de Jesús | Ref: casa blanca | Cliente: Luis P. | Teléfono: 09X XXX XXXX |
Pago: efectivo"
JSON: {"codigo": "RA-1001", "fecha": "02/12/2026", "hora_comanda": "19:05",
"restaurante": "Pizza Hut", "productos": ["2 x Pizza mediana"], "tipo": "caliente",
"preparacion_min": 15, "direccion_entrega": "Av. América y Av. Mariana de Jesús",
"referencia": "casa blanca", "cliente": "Luis P.", "telefono": "09X XXX XXXX",
"pago": "efectivo"}
"""


def _resolver(ruta: str) -> Path:
    p = Path(ruta)
    if not p.exists():
        p = BASE / ruta
    if not p.exists():
        p = BASE / "imagenes" / Path(ruta).name
    return p


def leer(ruta_imagen: str) -> dict:
    p = _resolver(ruta_imagen)
    if not p.exists():
        return {"ok": False, "error": f"No encuentro la imagen '{ruta_imagen}'."}
    mime = mimetypes.guess_type(p.name)[0] or "image/png"
    b64 = base64.b64encode(p.read_bytes()).decode()
    msg = HumanMessage(content=[
        {"type": "text", "text": PROMPT_COMANDA},
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
    ])
    texto = get_llm().invoke([msg]).content
    if isinstance(texto, list):
        texto = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in texto)
    m = re.search(r"\{.*\}", texto, re.S)
    try:
        datos = json.loads(m.group(0) if m else texto)
    except json.JSONDecodeError:
        return {"ok": False, "error": "La respuesta del modelo no fue un JSON válido.", "crudo": texto}
    faltan = [c for c in CAMPOS_OBLIGATORIOS if not datos.get(c)]
    return {"ok": not faltan, "comanda": datos, "faltan": faltan}


@tool
def leer_comanda(ruta_imagen: str) -> str:
    """Lee la foto de una comanda (ej. 'imagenes/comanda_RA-2041.png') y devuelve en JSON:
    código, hora de la comanda, restaurante, productos, tipo de comida, preparación y
    dirección de entrega. Si falta un dato, lo indica en 'faltan'."""
    try:
        return json.dumps(leer(ruta_imagen), ensure_ascii=False)
    except Exception as e:  # noqa: BLE001
        return json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}, ensure_ascii=False)
