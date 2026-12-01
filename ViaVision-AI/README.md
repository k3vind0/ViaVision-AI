# VíaVision AI

Prototipo de inspección vial del **Grupo 11** (Sistemas Inteligentes — VI ciclo, Universidad Nacional de Trujillo, 2026-II). Integra detección visual de deterioros, estimación de prioridad tabular, recuperación documental normativa, evaluación de incertidumbre/discrepancia y aprobación humana mediante LangGraph en un expediente JSON/Markdown validado con Pydantic.

- **Repositorio oficial:** https://github.com/k3vind0/ViaVision-AI
- **Integrantes y roles:**
  - **Kevin Alexis Alva Neciosup** — Ingeniería de Datos, ML y Visión Computacional
  - **Aguilar Meza Yolver Yonel** — LLM, LangChain y Pipeline RAG
  - **Chacon Garcia Anthony Alexander** — Orquestación LangGraph, UI Streamlit y QA

## Estructura del repositorio

```text
ViaVision-AI/
├── app.py                          # Interfaz Streamlit principal (3 escenarios, diálogo evidencia, descarga dual)
├── configs/settings.yaml           # Parámetros centralizados (visión, ML, RAG, logging)
├── data_sample/                    # Corpus normativo (13 fichas), 2 fotos demo, manifiesto GT y CSV sintético
├── docs/                           # Documentación técnica, capturas reales y entregables académicos
├── models/                         # road_damage.onnx (YOLO11n) y demo.joblib (LogisticRegression)
├── notebooks/Experimentacion.ipynb # Cuaderno reproducible de experimentación
├── results/                        # Métricas JSON/CSV, trazas LangGraph y figuras PNG
├── scripts/                        # Entrenamiento ML, evaluación visual/RAG, capturas y generación documental
├── src/
│   ├── config.py                   # Carga YAML y logging estructurado (logs/viavision.log)
│   ├── schemas.py                  # Esquemas Pydantic v2 y contrato ExpedientePreliminar
│   ├── data/                       # Generador coherente por tramo y validación tabular
│   ├── ml/                         # Baseline por regla, candidatos, entrenamiento, inferencia y extrapolación
│   ├── vision/                     # Detector YOLO11n ONNX y evaluador AP@50 / tabla por umbral
│   ├── rag/                        # Chunking, índice híbrido (TF-IDF + SVD), filtro 4 categorías y verificación léxica
│   ├── agents/                     # Grafo LangGraph tipado (validación temprana, discrepancia e interrupt humano)
│   └── ui/                         # Componentes modulares, diálogo «Ver evidencia» y estilos CSS accesibles
└── tests/                          # Suite automatizada pytest (30 pruebas offline: ML, Visión, RAG, Grafo, UI)
```

## Ejecutar la demo local

Compatible con **Python 3.12 – 3.14** (verificado en **Python 3.14.2**, Windows/Linux/macOS). Abrir una terminal dentro de la carpeta `ViaVision-AI`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Abrir `http://localhost:8501`. En el modo **Demostración** (100 % offline, sin `OPENAI_API_KEY`):

1. Seleccionar `tramo-ejemplo.jpg` o `fhwa-bache.jpg` en **Imagen de muestra** (o subir JPG/PNG/WebP) y pulsar **Analizar tramo**.
2. Variar el **Tráfico diario (vehículos)** de `500` a `9800` veh/día en vía `colectora` para observar el cambio de prioridad (`Baja · 7.0/100` → `Media · 60.4/100` → `Alta · 99.1/100`) y el aviso de **extrapolación de tráfico** fuera del rango de entrenamiento (`[2373, 7797]` veh/día).
3. Revisar los 4 KPIs superiores y las 3 pestañas reales:
   - `Escenario 1 · Visión (YOLO11n)` y el diálogo **Ver evidencia** (cajas GT en verde vs predicciones en naranja, conteo `TP/FP/FN` y diagnóstico o aviso cuando la foto subida no tiene GT).
   - `Escenario 2 · Prioridad y Factores (ML)` (puntaje por regla `0–100`, probabilidades no calibradas del modelo, margen/entropía y factores).
   - `Escenario 3 · Evidencia RAG y Traza LangGraph` (respuesta con citas `[ID]`, fichas recuperadas, `modo_evidencia` y latencias por nodo).
4. Interactuar con el **Asistente contextual multi-turno** (por ejemplo `¿En qué sección se sustenta la prioridad?` o pruebas fuera de dominio / inyección).
5. Aprobar en **Control Humano Obligatorio (LangGraph interrupt)** para habilitar la descarga dual (**Descargar expediente (.json)** y **Ficha legible (.md)**), o pulsar **Rechazar revisión** (`rechazado_humano`, sin expediente ni descarga).

El modo local ejecuta recuperación híbrida offline (TF-IDF + índice vectorial denso SVD) con guardia anti-inyección y verificación léxica de citas. Para activar redacción estructurada (Pydantic) con LLM, copiar `.env.example` a `.env` y configurar `OPENAI_API_KEY`. Si falla la API, expira el timeout o la respuesta omite citas válidas, el sistema retorna automáticamente al respaldo local (`modo_evidencia="offline"`). El modo **Piloto con datos validados** permanece deshabilitado hasta entrenar `models/validado.joblib` con registros reales.

## Reproducir

### Disposición del repositorio y entorno verificado

- **Estructura git local vs entrega local:** En el repositorio git local (`origin https://github.com/k3vind0/ViaVision-AI.git`), la raíz corresponde al nivel contenedor donde `ViaVision-AI/` convive como subcarpeta junto al paquete de entrega (en la entrega local de la asignatura se ubica en `Semana 15/ViaVision-AI/`). Si al clonar desde GitHub (`git clone https://github.com/k3vind0/ViaVision-AI.git`) aparece la subcarpeta `ViaVision-AI/`, ingresar con `cd ViaVision-AI` antes de ejecutar los comandos; si el remoto expone directamente el contenido del proyecto, permanecer en la raíz clonada *(la disposición exacta del remoto en GitHub no se verificó directamente por operar 100 % offline)*.
- **Instalación del entorno (PowerShell, Python 3.14.2):**

```powershell
# 1. Crear y activar el entorno virtual dentro de ViaVision-AI/
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Instalar dependencias principales (requiere acceso a PyPI únicamente durante la instalación)
python -m pip install -r requirements.txt

# 3. Instalar herramientas de pruebas, cuaderno y capturas (pytest, nbclient, playwright)
python -m pip install -r requirements-dev.txt

# 4. Opcional: dependencias para regenerar documentos (PDF/PPTX/DOCX) y póster
python -m pip install -r requirements-docs.txt
```

### Ejecución 100 % offline (sin `OPENAI_API_KEY`)

```powershell
# 1. Suite automatizada completa (30 pruebas offline: ML, Visión, RAG, LangGraph, Streamlit)
python -m pytest -v

# 2. Entrenamiento tabular sin fugas (genera models/demo.joblib, tablas CSV, split_demo.csv y figuras PNG)
python -m scripts.train_ml

# 3. Evaluación visual sobre el manifiesto demo (2 imágenes / 3 cajas GT)
python -m scripts.evaluate_vision data_sample/vision_demo_manifest.json --output results/vision_demo.json

#    Con figura comparativa adicional (GT vs YOLO11n):
python -m scripts.evaluate_vision data_sample/vision_demo_manifest.json --output results/vision_demo.json --figure results/fig_vision_fhwa_analisis.png

# 4. Evaluación integrada del flujo LangGraph, 24 consultas RAG, banco congelado de 12 y comparativa Sin-RAG vs Con-RAG
python -m scripts.evaluate_demo

# 5. Interfaz web interactiva Streamlit (http://localhost:8501)
streamlit run app.py

# 6. Capturas automatizadas de la interfaz (en otra terminal, con streamlit run app.py activo en :8501)
python -m scripts.capture_screenshots
#    Opcional: guardar directamente en docs/capturas
python -m scripts.capture_screenshots --output-dir docs/capturas

# 7. Regeneración del póster PDF (requiere entorno con requirements-docs.txt, ejecutado desde ViaVision-AI/)
python scripts/build_poster.py

# 8. Grabación automatizada del video demo MP4 (Playwright + PowerPoint COM, sin ffmpeg externo)
python -m scripts.record_demo --resolution 1080
```

Para entrenar con registros reales autorizados y habilitar el modo **Piloto con datos validados**:

```powershell
python -m scripts.train_ml --csv data_private/tramos.csv --grupo id_tramo
```

El CSV debe incluir las columnas de `data_sample/tramos_sinteticos.csv`, etiquetas en `prioridad_validada` (`baja`, `media`, `alta`) y un identificador de agrupación (`--grupo id_tramo` o `distrito`).

Nota sobre archivos en `results/`: `results/demo_antes_filtro.json` se conserva como registro histórico previo a la ampliación del filtro de dominio y guardia anti-inyección; `results/demo.json`, `results/rag_eval_24.csv`, `results/rag_eval_generalizacion.csv`, `results/rag_eval_resumen.json` y `results/trazas_flujo.json` contienen la auditoría vigente.

## Métricas verificadas (corte auditado)

### Visión computacional (`models/road_damage.onnx`, YOLO11n ONNX)

Evaluación de protocolo sobre `2` imágenes / `3` cajas GT en `data_sample/vision_demo_manifest.json` (muestra demostrativa sin validez estadística ni independencia de campo: `tramo-ejemplo.jpg` con `2` GT comparte origen con el repositorio del ONNX y `fhwa-bache.jpg` con `1` GT ilustra un fallo operativo compuesto). El tensor ONNX `[1, 7, 8400]` exporta `["Pothole", "Crack", "Manhole"]`, activas `["Bache", "Grieta"]` tras excluir `"Tapa de registro"` (sin subtipos de grieta ni CNN baseline entrenada).

- **Ranking `AP@50` (COCO-101 sobre detecciones `>= 0.01`, `IoU >= 0.50`):** `mAP@50 = 0.8653` (`Bache = 0.8653`; `Grieta = N/A` sin GT). No equivale al recall ni a la precisión del punto operativo.
- **Puntos operativos del mismo modelo YOLO11n ONNX vs heurística de contraste (`_contrast_baseline`, sin entrenamiento):**

| Punto operativo / heurística | Clase | Soporte GT | TP | FP | FN | Precisión | Recall | Estado |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `YOLO11n` umbral `0.25` | `Bache` | 3 | 2 | 0 | 1 | `1.0000` (2/2) | `0.6667` (2/3) | `evaluado` |
| `YOLO11n` umbral `0.25` | `Grieta` | 0 | 0 | 1 | 0 | `0.0000` (0/1) | `N/A` | `solo_falsos_positivos` |
| `YOLO11n` umbral `0.25` | `micro_global` | 3 | 2 | 1 | 1 | `0.6667` (2/3) | `0.6667` (2/3) | `evaluado` |
| `YOLO11n` umbral `0.50` | `Bache` | 3 | 1 | 0 | 2 | `1.0000` (1/1) | `0.3333` (1/3) | `evaluado` |
| `YOLO11n` umbral `0.50` | `Grieta` | 0 | 0 | 0 | 0 | `N/A` | `N/A` | `sin_positivos_evaluables` |
| `YOLO11n` umbral `0.50` | `micro_global` | 3 | 1 | 0 | 2 | `1.0000` (1/1) | `0.3333` (1/3) | `evaluado` |
| `_contrast_baseline` (umbral `0.25`, confianza fija `0.30`) | `micro_global` | 3 | 0 | 2 | 3 | `0.0000` (0/2) | `0.0000` (0/3) | `evaluado` |

En `fhwa-bache.jpg`, a `0.25` ocurre un fallo compuesto (`1 FP Grieta` al `0.2932` con `IoU=0.0437` y `1 FN Bache` porque la caja `Bache` bien localizada con `IoU=0.8492` alcanza `0.1635 < 0.25`).

### ML tabular (`models/demo.joblib`)

- **Particiones disjuntas por `id_tramo` (`seed=42`):** `360` observaciones / `120` tramos totales (`97` baja, `168` media, `95` alta) → `270` obs / `90` tramos en train (`78` baja, `118` media, `74` alta) con `StratifiedGroupKFold` de `4` pliegues (`69/66/66/69` obs) y `90` obs / `30` tramos en test intacto (`19` baja, `50` media, `21` alta).
- **Selección exclusivamente por `f1_validacion` (`Macro-F1` CV):** Ganador `regresion_logistica` (`C=5.0`): `f1_train = 0.9065`, `f1_validacion = 0.8733 ± 0.0566`, `f1_test = 0.8710`, `recall_alta = 0.8095` (`17/21`), `mae_ordinal = 0.1222`, `exactitud_test = 0.8778` (`79/90`). Supera a `random_forest` (`f1_val = 0.7927`, `f1_test = 0.8477`, `mae_ordinal = 0.1444`), `gradient_boosting` (`f1_val = 0.8100`, `f1_test = 0.7790`, `mae_ordinal = 0.2111`), `regla_baseline` (`f1_val = 0.6609`, `f1_test = 0.6033`, `mae_ordinal = 0.4111`) y `dummy_frecuente` (`f1_val = 0.2028`, `f1_test = 0.2381`, `mae_ordinal = 0.4444`).
- **Subgrupos y extrapolación:** En `3` de los `7` subgrupos de test (`tipo_via=arterial`, `severidad_inspeccionada=0` y `severidad_inspeccionada=3`) una clase tiene soporte `0`, por lo que `macro_f1` cae (`0.5889`, `0.5862`, `0.6667`) frente a `macro_f1_clases_presentes` (`0.8833`, `0.8792`, `1.0000`). En vía `colectora`, los valores de demostración `500` y `9800` veh/día caen fuera de `[2373, 7797]` veh/día observado en train y disparan aviso de extrapolación.

### RAG, LangGraph y pruebas automatizadas

- **Corpus (`data_sample/corpus.json`):** `13` fichas (`8` FHWA-HRT-13-092 y `5` MTC MCV-2014/2016; `10` `parafrasis_documental` y `3` `regla_equipo`), todas con `verificacion="pendiente_pdf_original"` al no existir PDFs originales en el worktree.
- **Banco de 24 consultas (`results/rag_eval_24.csv`):** `24/24` (`100 %`) exactitud global de categoría (`12/12` `respondida` con `Hit@3 = 1.0000` y `MRR = 1.0000`; `6/6` `fuera_de_dominio`; `6/6` `inyeccion_bloqueada`), respaldo léxico de citas `12/12` (`100 %`) con RAG vs `0/12` (`0 %`) sin RAG.
- **Banco congelado de generalización de 12 consultas (`results/rag_eval_generalizacion.csv`):** `9/12` (`75.0 %`) exactitud global sin ajuste posterior: `respondida` `3/3` (`Hit@3 = 1.0000`, `MRR = 0.8333`), `fuera_de_dominio` `3/3`, `inyeccion_bloqueada` `3/3`, **`sin_evidencia` `0/3`** (el retriever superó `min_similarity = 0.08` con similitud `0.355–0.584` en consultas viales no cubiertas sobre IRI, cunetas y pintura).
- **LangGraph y `pytest`:** Grafo de 7 nodos con corte temprano en `verificar_metadatos`, 4 `estado_final` (`entrada_invalida`, `abstencion_incertidumbre`, `rechazado_humano`, `aprobado`), `evaluar_discrepancia`, `5` trazas auditadas (`results/trazas_flujo.json`), `11/11` pruebas funcionales (`results/demo.json`) y **`30` pruebas `pytest` aprobadas offline** (incluyendo mocks de `ChatOpenAI`).

## Capturas de la interfaz (`docs/capturas/`)

- [01-interfaz-inicial.png](docs/capturas/01-interfaz-inicial.png) — Cabecera institucional UNT Grupo 11, barra lateral `Tramo vial` y formulario inicial.
- [02-escenario1-vision.png](docs/capturas/02-escenario1-vision.png) — KPIs superiores, pestaña `Escenario 1 · Visión (YOLO11n)` e imagen con detecciones.
- [03-escenario2-prioridad.png](docs/capturas/03-escenario2-prioridad.png) — Pestaña `Escenario 2 · Prioridad y Factores (ML)` con tráfico `9800` veh/día, aviso de extrapolación y probabilidades.
- [04-escenario3-rag-traza.png](docs/capturas/04-escenario3-rag-traza.png) — Pestaña `Escenario 3 · Evidencia RAG y Traza LangGraph` con ficha `MTC-410`, latencias y panel de revisión humana.
- [05-aprobado-expediente.png](docs/capturas/05-aprobado-expediente.png) — Estado `aprobado` y descarga dual (**Descargar expediente (.json)** + **Ficha legible (.md)**).
- [06-evidencia-visual.png](docs/capturas/06-evidencia-visual.png) — Diálogo **Ver evidencia** comparando cajas GT en verde frente a predicciones en naranja.
- [07-caso-negativo-abstencion.png](docs/capturas/07-caso-negativo-abstencion.png) — Abstención verificable ante consulta fuera de dominio (`¿Cuál es la receta del ceviche?`).

## Video demostrativo (`docs/Video_demo_ViaVision_AI.mp4`)

- **Generación y alcance real:** producido mediante `scripts/record_demo.py` ejecutando un recorrido en vivo de `app.py` (`http://localhost:8501`, 100 % offline en modo **Demostración**) capturado con Playwright en `33` fotogramas PNG secuenciales (`1920×1080`) y ensamblado en MP4 (`00:00:58`, `12.24 MB`) vía PowerPoint COM (`CreateVideo`), con barra superior de paso actual y **sin audio/narración en vivo** (la captura `.webm` nativa de Playwright se omitió al no existir binario `ffmpeg` en el entorno offline).
- **Recorrido mostrado:** Tramo A (`fhwa-bache.jpg` → `abstencion_incertidumbre`, diálogo **Ver evidencia** con `TP=0, FP=1, FN=1` y `0` botones de descarga) y Tramo B (`tramo-ejemplo.jpg`, `9800` veh/día en `colectora` con aviso de extrapolación, pestañas `Escenario 2` y `Escenario 3`, consulta en chatbot citando `[MTC-410]`/`[MTC-415]`/`[FHWA-B8]`, aprobación HITL y descarga dual `.json`/`.md`). Los escenarios complementarios (`rechazado_humano` y `entrada_invalida`) están verificados en `results/trazas_flujo.json`, `tests/test_streamlit.py` y el guion en vivo de [Guion-de-feria.md](docs/Guion-de-feria.md).

## Arquitectura integrada

```mermaid
flowchart TD
    A["Formulario Streamlit"] --> M0["verificar_metadatos"]
    M0 -->|entrada_invalida| E0["Fin temprano (0 inferencias)"]
    M0 -->|válida| M["calcular_prioridad (ML + incertidumbre)"]
    M --> V["detectar_danos (YOLO11n ONNX)"]
    V --> R["recuperar_normativa + answer (RAG híbrido + guardia)"]
    R --> U["evaluar_incertidumbre (+ evaluar_discrepancia)"]
    U -->|abstencion_incertidumbre| E1["Fin: verificación en campo"]
    U -->|revisable| H{"revision_humana (interrupt)"}
    H -->|Aprobar| E["registrar_inspeccion_preliminar (aprobado: .json + .md)"]
    H -->|Rechazar| F["rechazado_humano (sin expediente ni descarga)"]
```

## Datos, fuentes y alcance

- **Visión:** YOLO11n externo de Rishabh Aryan sobre el dataset de Lorenzo Arcioni (`commit 31406345c784f2e66216f42a221627da2e26e7c8`). `tramo-ejemplo.jpg` proviene de `docs/samples/sample4.jpg` de ese repositorio (origen compartido con el modelo ONNX); `fhwa-bache.jpg` proviene de FHWA-HRT-13-092 (Fig. 28). El método de anotación de las cajas del manifiesto demo figura como *no documentado en el repositorio; pendiente de confirmar por el equipo*.
- **Prioridad:** `360` filas sintéticas coherentes de `120` tramos (`tipo_via` constante y progresión anual por tramo). Las métricas reflejan el generador sintético mientras no se disponga de registros municipales validados.
- **RAG:** `13` fichas (`10` paráfrasis documentales y `3` reglas de equipo) de FHWA-HRT-13-092 y Manual de Carreteras MTC, todas con estado `pendiente_pdf_original` en ausencia de los PDFs oficiales en el repositorio.
- **Alcance territorial:** Provincia de Trujillo, La Libertad. Las ubicaciones de demostración se exportan marcadas como `simulado`.
