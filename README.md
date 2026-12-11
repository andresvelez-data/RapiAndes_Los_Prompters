# 🛵 RapiBot — Asistente de Reparto de RapiAndes S.A.

Proyecto Final 2026 · Semillero de Inteligencia Artificial
**Equipo:** Los Prompters · **Empresa:** RapiAndes (Equipo 2)

| Integrante | Rol principal |
|---|---|
| Andrés Steven Vélez Landaverea | Orquestador y tool de rutas (fuerza bruta, heurística, mapa) |
| Anthony Cruz | Agente de Normativa (RAG, chunking por sección, experimentos de `top_k`) |
| Kelly Medina | Agente de Lugares (búsqueda semántica, desambiguación, geocodificación) |
| Sharick Barros | Agentes Multimodal y de Acción (lectura de la comanda, registro con validación) |

🎥 **Video (máx. 10 min):** _(pegar aquí el enlace de YouTube o Drive)_

Asistente conversacional con **LangChain + Google Gemini**. Lee comandas, responde dudas de las políticas, ubica los restaurantes y calcula el orden óptimo de recogidas y entregas sobre el mapa real de Quito.

---

## 1. Instalación y ejecución

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env          # Windows: copy .env.example .env  → pega tu GOOGLE_API_KEY (Google AI Studio)
python ingesta.py             # crea las 2 colecciones de Chroma (solo la primera vez)
python main.py                # chat con RapiBot
```

| Script | Qué hace | ¿Necesita API key? |
|---|---|---|
| `ingesta.py` | Crea las colecciones `rapiandes_normativa` y `rapiandes_restaurantes` | Sí |
| `main.py` | Chat por consola con memoria (`/nuevo`, `/tokens`, `/salir`) | Sí |
| `demo_escenario.py` | Corre el escenario del enunciado + los 5 casos de control (para el video) | Sí |
| `comparacion_rutas.py` | Fuerza bruta vs heurística en 13 casos → `salidas/comparacion_rutas.csv` | **No** |
| `experimentos.py tokens / topk / fallos` | Experimentos de la Clase 1, 5 y 4 | Sí |
| `experimentos.py geocode` | Cruce en el grafo vs `ox.geocode` → `salidas/geocodificacion.csv` | **No** (necesita internet) |

Salidas: `salidas/mapa_ruta.html` (ruta numerada), `registro_rutas.txt` (registros), `salidas/comparacion_rutas.csv` y `salidas/geocodificacion.csv`.

> El grafo de calles (`datos_mapa/grafo_rapiandes_drive.graphml`) ya viene en el repositorio: las rutas se calculan sin internet.

---

## 2. Arquitectura

```text
                        ┌───────────────────────────────┐
   Repartidor (chat) ──►│  ⭐ ORQUESTADOR  (RapiBot)     │ create_agent + Gemini + InMemorySaver
                        └───────────────┬───────────────┘
      ┌──────────────┬──────────────────┼────────────────┬───────────────┐
      ▼              ▼                  ▼                ▼               ▼
 🧠 Normativa    📍 Lugares          🗺️ Rutas         🖼️ Multimodal    ✍️ Acción
 consultar_      buscar_restaurante  calcular_ruta_   leer_comanda     registrar_ruta
 normativa       ubicar_direccion    reparto
 Chroma (19      Chroma (120 fichas) grafo OSM +      Gemini visión    registro_rutas.txt
 secciones)      + difflib + cruces  fuerza bruta     JSON Few Shot    + control §11
```

| Archivo | Agente / tool | Detalle |
|---|---|---|
| `agentes/normativa.py` | 🧠 `consultar_normativa` | RAG: recupera `top_k=3` secciones, si la similitud top1 < 0,45 responde "No tengo esa información" sin llamar al LLM; si no, el LLM responde solo con el contexto y cita la sección |
| `agentes/lugares.py` | 📍 `buscar_restaurante` | 1) nombre aproximado (difflib) para errores de escritura y nombres repetidos; 2) búsqueda semántica coseno. Devuelve `ENCONTRADO`, `AMBIGUO` (con opciones) o `NO_ENCONTRADO` |
| `agentes/lugares.py` + `geo.py` | 📍 `ubicar_direccion` | Ubica cruces de calles **en el propio grafo** (nodos donde se tocan las dos calles, offline); respaldo con `ox.geocode`. Detecta zonas fuera de cobertura |
| `agentes/rutas.py` + `rutas_core.py` | 🗺️ `calcular_ruta_reparto` | Sistema de control + matriz Dijkstra + fuerza bruta con poda + heurística + mapa folium |
| `agentes/multimodal.py` | 🖼️ `leer_comanda` | Gemini con visión, prompt con Few Shot, salida JSON validada |
| `agentes/accion.py` | ✍️ `registrar_ruta` | Valida los datos obligatorios de la sección 11 antes de escribir |
| `orquestador.py` | ⭐ | System prompt (rol, tarea, formato, restricciones, Few Shot del JSON de paradas) |

---

## 3. La tool de rutas (Pickup and Delivery con precedencia)

Índices: `0` = repartidor, `1..n` = recogidas (R), `n+1..2n` = entregas (E).

1. Se ubica cada punto en el nodo más cercano del grafo (`ox.distance.nearest_nodes`).
2. Matriz de distancias 11×11 con Dijkstra (`single_source_dijkstra_path_length`, grafo **dirigido**: respeta los sentidos de las calles).
3. **Modelo de tiempo** (Política §6 y §7): moto 22 km/h (15 km/h de 17:00 a 19:30), bici 14 km/h, +3 min por parada, espera si se llega antes de que el pedido esté listo. Si la comanda trae hora (12:40) y preparación (12 min), el pedido está listo a las 12:52.
4. **Restricciones:** recoger antes de entregar, máx. 3 pedidos en la mochila (2 en bici o con lluvia), tiempo máx. caliente 30 / fría 45 / helada 20 min desde la recogida.
5. **Objetivo:** mínimo de km entre los órdenes que cumplen todo. Si ninguno cumple el tiempo máximo, se busca el que menos se pasa y se devuelve `aviso_soporte` (Política §5).
6. **Pago** (§8): USD 1,50 por pedido + USD 0,35 por km con al menos un pedido en la mochila + USD 1,00 de bono si se entrega antes de la mitad del tiempo máximo.

### Algoritmos comparados

| | Fuerza bruta con poda (DFS) | Vecino más cercano con precedencia |
|---|---|---|
| Idea | Explora todos los órdenes válidos y corta una rama si ya supera el mejor km, si llena la mochila o si un pedido a bordo ya no llega a tiempo | En cada paso va a la parada factible más cercana |
| Resultado | Óptimo exacto (verificado contra la enumeración completa de las 113 400 permutaciones: mismo resultado) | Rápido pero sin garantía |

### Resultado del escenario de prueba (moto, Plaza Foch, 12:45)

**Orden óptimo:** R RA-2041 (Los Motes) → E RA-2041 (Amazonas y Colón) → R RA-2045 (Ceviches de la 10) → R RA-2042 (Pizza Planet) → E RA-2045 (Orellana y 12 de Octubre) → R RA-2044 (El Hornero) → R RA-2043 (Crepes & Waffles) → E RA-2042 (6 de Diciembre y Eloy Alfaro) → E RA-2043 (Rep. de El Salvador y Portugal) → E RA-2044 (Shyris y Naciones Unidas)

| Dato | Valor |
|---|---|
| Distancia total | 10,70 km (9,10 km con pedido) |
| Tiempo total | 65,3 min (6,1 min de espera en Los Motes), termina 13:50 |
| Postre helado RA-2043 | 13,2 min en mochila (límite 20) ✅ |
| Máx. en mochila | 3 |
| Pago estimado | USD 12,68 = 7,50 pedidos + 3,18 km + 2,00 bonos |

![Ruta del escenario en el mapa de Quito](salidas/mapa_ruta.png)

> Supuesto: los pedidos sin tipo se toman como **caliente** (el límite más estricto después del helado) y los que no tienen preparación, como ya listos. La tool lo devuelve en `supuestos`.

### Comparación (`python comparacion_rutas.py`)

| Caso | Pedidos | Exacta km | Heurística km | Dif. km | Exacta s | Heurística s | Nodos DFS | Heurística fuera de tiempo |
|---|---|---|---|---|---|---|---|---|
| Escenario del enunciado | 5 | 10,70 | 14,53 | +35,8 % | 0,036 | 0,0001 | 7 498 | 1 (RA-2044) |
| Aleatorio s=1 | 3 | 7,37 | 8,66 | +17,5 % | 0,001 | 0,0001 | 135 | 1 |
| Aleatorio s=2 | 3 | 10,70 | 10,70 | 0,0 % | 0,0004 | 0,0001 | 91 | 0 |
| Aleatorio s=3 | 3 | 7,33 | 7,33 | 0,0 % | 0,0003 | 0,0001 | 74 | 0 |
| Aleatorio s=1 | 4 | 14,68 | 12,96 | −11,7 % | 0,004 | 0,0001 | 637 | 2 |
| Aleatorio s=2 | 4 | 16,88 | 18,56 | +10,0 % | 0,004 | 0,0001 | 431 | 1 |
| Aleatorio s=3 | 4 | 8,74 | 9,90 | +13,3 % | 0,004 | 0,0001 | 630 | 1 |
| Aleatorio s=1 | 5 | 15,39 | 14,66 | −4,7 % | 0,032 | 0,0001 | 4 274 | 1 |
| Aleatorio s=2 | 5 | 24,90 | 23,18 | −6,9 % | 0,036 | 0,0002 | 3 557 | 1 |
| Aleatorio s=3 | 5 | 13,71 | 16,02 | +16,8 % | 0,026 | 0,0002 | 2 990 | 2 |
| Aleatorio s=1 | 6 | 16,36 | 16,50 | +0,9 % | 0,443 | 0,0002 | 50 323 | 1 |
| Aleatorio s=2 | 6 | 26,31 | 20,84 | −20,8 % | 0,133 | 0,0001 | 24 533 | 1 |
| Aleatorio s=3 | 6 | 16,63 | 19,53 | +17,4 % | 0,088 | 0,0001 | 17 158 | 2 |

La fuerza bruta cumplió las reglas en los 13 casos (0 pedidos fuera de tiempo). La heurística llegó tarde con algún pedido en 11 de 13.

**Lectura:** cuando la heurística sale *más corta* (diferencia negativa) es porque **incumple el tiempo máximo** de algún pedido; no es una solución válida. La fuerza bruta siempre cumple las reglas y, gracias a la poda, con 5 pedidos explora ~7 500 nodos en vez de 113 400 hojas (~0,03 s). De 5 a 6 pedidos los nodos explorados pasan de ~4 000 a hasta ~50 000 (×10): con más de 7–8 pedidos crecería mucho y ahí convendría OR-Tools (reto bonus).

---

## 4. Decisiones de chunking, top_k y prompts

- **Normativa:** 1 chunk por sección numerada (regex `^\d+\. MAYÚSCULAS`) → 19 chunks (11 de políticas + 8 del manual). Metadata: documento, archivo, sección y título, para poder citar.
- **Lugares:** 1 chunk por ficha (120). El texto embebido es nombre, categoría, parroquia y dirección; **LATITUD/LONGITUD van solo en la metadata**.
- **Métrica:** coseno (`hnsw:space: cosine`); similitud = 1 − distancia.
- **top_k (Clase 5)** — `python experimentos.py topk`:

  | Colección | top_k=1 | top_k=3 / 4 | top_k=5 / 8 |
  |---|---|---|---|
  | Normativa (8 preguntas, ¿sale la sección correcta?) | 8/8 | 8/8 (k=3) | 8/8 (k=5) |
  | Lugares (4 descripciones sin nombre exacto) | 3/4 | 4/4 (k=4) | 4/4 (k=8) |

  Similitud top1 media en normativa: 0,718. **Elegimos normativa k=3**: con k=1 ya acierta, pero algunas preguntas tocan dos secciones (por ejemplo pago y tiempo máximo) y 3 chunks son solo ~200 tokens más. **Lugares k=4**: con k=1 falla 1 de 4 descripciones y k=8 no mejora; además se necesitan al menos 2–3 resultados para detectar empates (desambiguación).
- **Desambiguación:** si dos candidatos quedan a menos de 0,03 de similitud, o varios nombres se parecen ≥ 0,80 (ej. "Mc Donald´S", "Mc Donald'S", "Mc Donalds"), la tool devuelve `AMBIGUO` y el orquestador pregunta.
- **Fallo semántico y mitigación (Clase 4)** — `python experimentos.py fallos`:

  | Consulta | Solo semántica (top1, similitud) | Con mitigación |
  |---|---|---|
  | Crepes and Wafles | Crepes & Waffles (0,708) | Crepes & Waffles (nombre aproximado) |
  | mcdonals | Mc Donalds (0,713) | **AMBIGUO:** Mc Donalds, Mc Donald´S, Mc Donald'S |
  | el ornero | El Hornero (0,601) | El Hornero (nombre aproximado) |
  | Dominos | Dominos Pizza (0,611) | **AMBIGUO:** Dominos Pizza, Domino´S Pizza |
  | pizza planeta | Pizza Planet (0,665) | Pizza Planet (nombre aproximado) |
  | los motes | Los Motes De La Cordero (0,615) | Los Motes De La Cordero (nombre aproximado) |

  **El fallo:** con errores de escritura la búsqueda semántica sí acierta el top1, pero con similitudes bajas (0,60–0,71), muy cerca del umbral de 0,55; un error más grande lo haría caer. Y lo más grave: cuando hay **cadenas con varios locales** ("mcdonals", "Dominos"), devuelve uno solo **sin avisar** que hay otros, así que el repartidor podría ir al local equivocado. **La mitigación** (difflib sobre los nombres normalizados, sin tildes ni apóstrofes) detecta esos casos como `AMBIGUO` y no depende de la similitud del embedding.
- **Prompts (Clase 3):** el system prompt del orquestador tiene rol, tarea, flujo, formato, restricciones y un ejemplo Few Shot del JSON de paradas. La normativa y la comanda tienen su propio prompt con formato y restricciones.
- **Modelo y temperatura (Clase 2):** `gemini-3.1-flash-lite` con `temperature=0`: necesitamos respuestas reproducibles y que copie bien los IDs y las direcciones; las rutas y el pago los calcula Python, no el modelo, así que no hace falta un modelo grande.
  **Costo por conversación:** el escenario completo (2 turnos) gastó **25 290 tokens de entrada y 1 101 de salida** en el orquestador. Con el precio de flash-lite (USD 0,25 por 1M de entrada y USD 1,50 por 1M de salida) son **≈ USD 0,008 por conversación**, unas 125 conversaciones por dólar, sin contar las llamadas internas de `leer_comanda` y `consultar_normativa` (pocas centenas de tokens cada una). Con la capa gratuita el costo es 0, pero hay límite de peticiones por minuto. La mayor parte de la entrada es el system prompt + las definiciones de las 6 tools, que se reenvían en cada llamada.
- **Tokens (Clase 1)** — `python experimentos.py tokens`:

  | Contenido | Tokens |
  |---|---|
  | Las 120 fichas de restaurantes | 12 625 |
  | Una ficha | 94 → con top_k=4 se envían ~376 |
  | Normativa completa (2 documentos) | 1 269 |
  | Grafo `.graphml` (5,1 MB) | ~1 277 971 |

  El grafo no cabe ni en la ventana de 1M de tokens de Gemini, y aunque cupiera, el LLM no calcula Dijkstra de forma fiable. Las fichas sí caben, pero mandarlas en cada llamada costaría ~33 veces más que los 4 chunks recuperados (12 625 vs ~376 tokens), y el agente hace varias llamadas por turno. Por eso el LLM solo recibe los k chunks recuperados y el JSON resumido de la ruta.

---

### Ubicación de las direcciones de entrega (`python experimentos.py geocode`)

Las entregas son cruces de calles. `ubicar_direccion` primero busca el cruce **en el propio grafo** (nodos donde se tocan las dos calles, sin internet) y solo si no lo encuentra usa `ox.geocode` (Nominatim) como respaldo.

| Dirección | Cruce en el grafo | `ox.geocode` (Nominatim) | Observación |
|---|---|---|---|
| Av. Amazonas y Av. Colón | -0.200246, -78.490999 | ❌ FALLA (`InsufficientResponseError`) | El grafo sí lo ubica |
| Av. 6 de Diciembre y Av. Eloy Alfaro | -0.186871, -78.479608 | ❌ FALLA | El grafo sí lo ubica |
| Av. República de El Salvador y Portugal | -0.181725, -78.480295 | ❌ FALLA | El grafo sí lo ubica |
| Av. Shyris y Naciones Unidas | -0.176616, -78.480906 | ❌ FALLA | El grafo sí lo ubica |
| Av. Orellana y Av. 12 de Octubre | -0.202415, -78.481205 | ❌ FALLA | El grafo sí lo ubica |
| Amazonas y Colon (sin tildes ni "Av.") | -0.200246, -78.490999 | ⚠️ -0.197749, -78.489993 | Nominatim responde, pero a **299 m** de la esquina. El grafo da el mismo punto que con tildes y "Av." |
| Av. Naciones Unidas y Shyris (orden inverso) | -0.176616, -78.480906 | ❌ FALLA | El grafo da el mismo punto que en el orden normal |
| Av. 6 de Diciembre y Av. 6 de Diciembre | no encontrado ✅ | ❌ FALLA | Antes el grafo devolvía un punto cualquiera de la avenida; se corrigió para rechazar una calle cruzada consigo misma |
| Calle Inventada y Av. Amazonas | no encontrado ✅ | ❌ FALLA | "No encuentro Calle Inventada en el mapa de la zona de cobertura…": se pide confirmar |
| Av. Interoceánica y Pampite (Cumbayá) | no encontrado ✅ | ❌ FALLA | Fuera de cobertura (Política, sección 2) |

**Casos en que falla `ox.geocode`:** falló en **9 de las 10 direcciones**. Nominatim no interpreta las intersecciones escritas como "Calle A y Calle B", que es justo el formato de las entregas en Quito, y devuelve `InsufficientResponseError` (sin resultados). En el único caso en que respondió ("Amazonas y Colon") el punto quedó a **299 m** de la esquina real: es un punto sobre una de las calles, no el cruce, y en moto eso es una cuadra o más de error. Además necesita internet y permite solo 1 petición por segundo. En cambio, el cruce en el grafo ubicó las 7 direcciones válidas y rechazó las 3 inválidas. Por eso el grafo es el método principal y Nominatim queda solo como respaldo.

## 5. Casos de control (`python demo_escenario.py control`)

| # | Mensaje | Qué pasa |
|---|---|---|
| 1 | "¿Qué hago si el cliente no contesta?" | Espera 5 min y hace 2 llamadas… (Políticas, sección 9) |
| 2 | "¿Cuánto cobra el restaurante por el envío?" | "No tengo esa información" |
| 3 | "Recoge en el Mc Donald's" | Pregunta cuál de los 3 (Naciones Unidas y América, Patria y 6 de Diciembre, Amazonas y República) |
| 4 | Entrega en Cumbayá | La tool lo rechaza: fuera de cobertura (sección 2) |
| 5 | Registro sin vehículo | `registrar_ruta` no escribe y pide el vehículo (sección 11) |

---

## 6. Limitaciones conocidas

- Varias fichas del geoportal comparten coordenadas (ej. 6 restaurantes en Amazonas y República), así que en el mapa se ven encimados.
- La zona de cobertura se valida con la parroquia de la ficha (restaurantes) y, para las entregas, con una caja aproximada de las 4 parroquias, una lista de sectores conocidos fuera de la zona (Cumbayá, Tumbaco, Puembo, Calderón, etc.) y, si no hay internet, comprobando si las calles existen en el grafo de la zona. No se usan los polígonos oficiales de las parroquias.
- `ox.geocode` necesita internet y falló en 9 de 10 cruces de calles (sección 4); por eso primero se buscan los cruces en el grafo. Si una calle no tiene nombre en OSM, el cruce no se encuentra y se pide una referencia más precisa.
- El tiempo de viaje usa velocidad promedio, no tráfico real. Las zonas peatonales de La Mariscal (viernes y sábados desde las 19:00) no se modelan en el grafo.
- La fuerza bruta es viable hasta ~7 pedidos; para más se recomienda OR-Tools.
- El fondo del mapa es Esri World Street Map: los tiles de OpenStreetMap devuelven 403 ("Access blocked") cuando el HTML se abre desde el disco, y CARTO ya pide API key.
- Con la API gratuita de Gemini puede aparecer el error 429 (límite de peticiones); `demo_escenario.py` espera 2 s entre mensajes.

---

## 7. Guion del video (máx. 10 min)

1. Arquitectura (1–2 min): diagrama de la sección 2.
2. Escenario completo (4–5 min): `demo_escenario.py escenario` → lectura de la comanda → orden óptimo → `salidas/mapa_ruta.html` → registro.
3. Casos de control (2 min): `demo_escenario.py control`.
4. Resultados y limitaciones (1–2 min): tabla de comparación y sección 6.

| Parte | Tiempo | Integrante | Tema |
|---|---|---|---|
| 1 | 0:00 – 2:30 | Sharick Barros | Presentación, arquitectura y lectura de la comanda |
| 2 | 2:30 – 5:00 | Kelly Medina | Restaurantes, fallos semánticos y direcciones |
| 3 | 5:00 – 7:30 | Andrés Vélez | Ruta óptima, mapa, comparación y registro |
| 4 | 7:30 – 10:00 | Anthony Cruz | Normativa, casos de control, tokens, costo y limitaciones |
