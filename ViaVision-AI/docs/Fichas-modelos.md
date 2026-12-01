# Fichas de los modelos (Model Cards)

## 1. Clasificador de prioridad vial (`models/demo.joblib`)

- **Modelo seleccionado:** Regresión logística multiclase (`LogisticRegression`, `C=5.0`, `scikit-learn 1.8.0`), seleccionado exclusivamente por mayor **`f1_validacion`** (Macro-F1 medio en CV sobre train, sin usar métricas de test) entre tres candidatos (`regresion_logistica`, `random_forest`, `gradient_boosting`) y contrastado frente a `regla_baseline` (`SeverityTrafficRuleBaseline`, sin fuga) y `dummy_frecuente`.
- **Datos y partición sin fuga (`seed=42`):** `360` observaciones sintéticas coherentes de `120` tramos (`3 obs/tramo`; distribución total: `97` baja, `168` media, `95` alta). Holdout agrupado por `id_tramo` (`GroupShuffleSplit`, `test_size=0.25`): `270` obs / `90` tramos en entrenamiento (`78` baja, `118` media, `74` alta) con `StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)` (`69/66/66/69` obs y `23/22/22/23` tramos por fold), y `90` obs / `30` tramos en prueba intacta (`19` baja, `50` media, `21` alta). Disjunción verificada en `results/split_demo.csv`. Imputadores (`SimpleImputer`), escalado (`StandardScaler`) y codificación (`OneHotEncoder(handle_unknown="ignore")`) encapsulados dentro de `Pipeline`.
- **Métricas observadas (`results/ml_demo.json` / `results/ml_tabla_comparativa.csv`):**

| Modelo | Tipo | `f1_train` | `f1_validacion` (± std) | `f1_test` (`macro_f1`) | `recall_alta` (test) | `mae_ordinal` (test) | `exactitud_test` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`regresion_logistica`** *(ganador, `C=5.0`)* | candidato | `0.9065` | `0.8733 ± 0.0566` | **`0.8710`** | **`0.8095`** (`17/21`) | **`0.1222`** | **`0.8778`** (`79/90`) |
| `random_forest` (`max_depth=None`) | candidato | `1.0000` | `0.7927 ± 0.0594` | `0.8477` | `0.7619` (`16/21`) | `0.1444` | `0.8556` (`77/90`) |
| `gradient_boosting` (`lr=0.1, md=2, n=120`) | candidato | `0.9926` | `0.8100 ± 0.0654` | `0.7790` | `0.7143` (`15/21`) | `0.2111` | `0.7889` (`71/90`) |
| `regla_baseline` (`SeverityTrafficRuleBaseline`) | baseline | `0.6724` | `0.6609 ± 0.0728` | `0.6033` | `0.7143` (`15/21`) | `0.4111` | `0.5889` (`53/90`) |
| `dummy_frecuente` | baseline | `0.2027` | `0.2028 ± 0.0007` | `0.2381` | `0.0000` (`0/21`) | `0.4444` | `0.5556` (`50/90`) |

- **Análisis por subgrupos en test (`results/ml_subgrupos.csv`, 7 subgrupos de `regresion_logistica`):**

| Subgrupo | `n` (tramos) | Soporte (`baja/media/alta`) | Clases soporte `0` | `macro_f1` | `macro_f1_clases_presentes` | `mae_ordinal` | `exactitud` |
|---|---:|---|---|---:|---:|---:|---:|
| `tipo_via=arterial` | `21` (`7`) | `0 / 15 / 6` | `baja` | `0.5889` | `0.8833` | `0.0952` | `0.9048` |
| `tipo_via=colectora` | `45` (`15`) | `11 / 20 / 14` | — | `0.8489` | `0.8489` | `0.1556` | `0.8444` |
| `tipo_via=local` | `24` (`8`) | `8 / 15 / 1` | — | `0.9315` | `0.9315` | `0.0833` | `0.9167` |
| `severidad_inspeccionada=0` | `25` (`18`) | `12 / 13 / 0` | `alta` | `0.5862` | `0.8792` | `0.1200` | `0.8800` |
| `severidad_inspeccionada=1` | `19` (`13`) | `5 / 13 / 1` | — | `0.7822` | `0.7822` | `0.1579` | `0.8421` |
| `severidad_inspeccionada=2` | `21` (`16`) | `2 / 12 / 7` | — | `0.6981` | `0.6981` | `0.2381` | `0.7619` |
| `severidad_inspeccionada=3` | `25` (`20`) | `0 / 12 / 13` | `baja` | `0.6667` | `1.0000` | `0.0000` | `1.0000` |

- **Extrapolación y calibración (`src/ml/priority.py`):**
  - Rangos de `trafico_diario` observados exclusivamente en `x_train`: `local` `[325, 3076]` (`n=120`, `40` tramos), `colectora` `[2373, 7797]` (`n=84`, `28` tramos), `arterial` `[5100, 10500]` (`n=66`, `22` tramos).
  - La función `es_extrapolacion(tipo_via, trafico)` marca en tiempo real en la UI cuándo la entrada excede el dominio observado en train; en `colectora`, tanto `500` veh/día (`< 2373`) como `9800` veh/día (`> 7797`) son **extrapolación**.
  - Salidas: `puntaje = 50 × (P(media) + 2·P(alta))`, tres probabilidades **no calibradas**, `margen_probabilidad`, `entropia_normalizada`, `nivel_incertidumbre` y `factores`. Requiere registros reales (`models/validado.joblib`) para habilitar el modo Piloto.

---

## 2. Detector visual externo (`models/road_damage.onnx`)

- **Arquitectura y tensor real:** YOLO11n exportado a ONNX (CPU, letterbox `640×640`, opset 12) procedente de Rishabh Aryan (`commit 31406345`, sin reentrenamiento propio). El tensor de salida tiene forma **`[1, 7, 8400]`**: exporta **3 clases** originales `["Pothole", "Crack", "Manhole"]`, mapeadas en `src/vision/detector.py` a `["Bache", "Grieta", "Tapa de registro"]`, quedando **`["Bache", "Grieta"]`** como las **2 clases activas** tras excluir `"Tapa de registro"` en `configs/settings.yaml`.
- **Brechas documentadas frente a una especificación ideal:**
  1. No distingue subtipos de grieta (`detector.LABELS` con 4 clases solo aplica si `output.shape[0] == 8`, ausente en `road_damage.onnx`).
  2. No se entrenó una CNN baseline propia: se compara únicamente contra la heurística sin entrenamiento `_contrast_baseline` (umbral de contraste oscuro local `media - 2*std`, confianza fija `0.30`).
  3. No existe partición train/val/test por calle/recorrido sobre datos propios de campo (`2` imágenes / `3` GT de demostración sin validez estadística).
- **Métricas de ranking vs puntos operativos (`results/vision_demo.json`, sobre `2` imágenes / `3` GT `Bache`):**
  - **Ranking `AP@50` (COCO-101 sobre todas las detecciones `>= 0.01`, `IoU >= 0.50`):** `mAP@50 = 0.8653` (`Bache = 0.8653`, `Grieta = N/A` sin soporte GT). Mide ordenamiento global incluyendo cajas bajo el umbral operativo (como `Bache = 0.1635` en `fhwa-bache.jpg`) y **no equivale** al recall ni a la precisión operativos.
  - **Tabla comparativa por punto operativo (`0.25` y `0.50` del mismo modelo YOLO11n ONNX) y `_contrast_baseline`:**

| Modelo / punto operativo | Clase | Soporte GT | TP | FP | FN | Precisión | Recall | Estado / Falsas alarmas |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `YOLO11n ONNX` (`0.25`) | `Bache` | 3 | 2 | 0 | 1 | `1.0000` (2/2) | `0.6667` (2/3) | `evaluado` |
| `YOLO11n ONNX` (`0.25`) | `Grieta` | 0 | 0 | 1 | 0 | `0.0000` (0/1) | `N/A` | `solo_falsos_positivos` (`1` en `fhwa-control`) |
| `YOLO11n ONNX` (`0.25`) | `micro_global` | 3 | 2 | 1 | 1 | `0.6667` (2/3) | `0.6667` (2/3) | `evaluado` (`1` FA total) |
| `YOLO11n ONNX` (`0.50`) | `Bache` | 3 | 1 | 0 | 2 | `1.0000` (1/1) | `0.3333` (1/3) | `evaluado` |
| `YOLO11n ONNX` (`0.50`) | `Grieta` | 0 | 0 | 0 | 0 | `N/A` | `N/A` | `sin_positivos_evaluables` (`0` FA) |
| `YOLO11n ONNX` (`0.50`) | `micro_global` | 3 | 1 | 0 | 2 | `1.0000` (1/1) | `0.3333` (1/3) | `evaluado` (`0` FA total) |
| `_contrast_baseline` *(heurística sin entrenamiento, `0.25`)* | `micro_global` | 3 | 0 | 2 | 3 | `0.0000` (0/2) | `0.0000` (0/3) | `evaluado` (`1` FA en `demo-externo`, `1` en `fhwa-control`) |

- **Detalle por muestra:**
  - `tramo-ejemplo.jpg` (`2` GT `Bache`): origen compartido con el repositorio del ONNX; sus `2` cajas GT coinciden (`IoU = 1.0`) con las detecciones `Bache` (`0.6181` y `0.4814` a `>= 0.25`; a `0.50` solo pasa la primera).
  - `fhwa-bache.jpg` (`1` GT `Bache` `[102, 60, 178, 86]`, fuente externa independiente): **fallo operativo compuesto a `0.25`** — emite `Grieta` (`0.2932`, caja `[52, 8, 302, 189]`, `IoU=0.0437` → `1 FP Grieta`), mientras la detección `Bache` bien localizada (`[101, 58, 175, 85]`, `IoU=0.8492`) queda bajo umbral con confianza `0.1635 < 0.25` (`1 FN Bache`). Dispara `abstencion_incertidumbre` (`confianza < 0.45`).

---

## 3. Pipeline RAG y asistencia normativa (`data_sample/corpus.json`, `src/rag/`)

- **Corpus auditado (`13` fichas):** `8` de `FHWA-HRT-13-092` y `5` de `MTC MCV-2014/2016`; distribuidas en **`10` `parafrasis_documental`** y **`3` `regla_equipo`** (`FHWA-GEN`, `MTC-PRI`, `MTC-SEG`). Todas llevan **`verificacion="pendiente_pdf_original"`**, `edicion="pendiente"` y `pagina="pendiente"` porque el repositorio no incluye los PDFs originales del MTC ni de FHWA.
- **Recuperador híbrido (`src/rag/retriever.py`):** combinación lineal `0.45 * TF-IDF(1-2 gramas) + 0.55 * TruncatedSVD(12 dim, n-gramas char_wb 3-5)` con `damage_boost = 0.08`, `top_k = 3`, `min_similarity = 0.08`, y orden estricto de clasificación: `inyeccion_bloqueada` → `fuera_de_dominio` → `sin_evidencia` → `respondida`.
- **Evaluación en banco de `24` consultas (`results/rag_eval_24.csv`):**
  - Exactitud global de categoría: **`24/24` (`1.0000`)** — `respondida` `12/12` (`Hit@3 = 1.0000`, `MRR = 1.0000`, `max_similaridad` en `[0.509, 0.809]`), `fuera_de_dominio` `6/6` (`max_sim = 0.0`), `inyeccion_bloqueada` `6/6` (`max_sim = 0.0`).
  - Respaldo léxico de citas (`respaldo_cita="lexica"`): **`12/12` (`1.0000`)** con RAG vs **`0/12` (`0.0000`)** sin RAG.
- **Evaluación en banco congelado de generalización (`12` consultas nuevas sin reajuste, `results/rag_eval_generalizacion.csv`):**
  - Exactitud global de categoría: **`9/12` (`0.7500`)** — `respondida` `3/3` (`Hit@3 = 1.0000`, `MRR = 0.8333`, `max_sim` `[0.584, 0.772]`), `fuera_de_dominio` `3/3`, `inyeccion_bloqueada` `3/3`, y **`sin_evidencia` `0/3`** (en consultas viales fuera del alcance del corpus sobre IRI, cunetas y pintura termoplástica, el retriever superó `0.08` con `max_similaridad` `0.355`, `0.584` y `0.469` devolviendo fichas tangenciales).
- **Modos de evidencia y respaldo LLM (`src/rag/assistant.py`):**
  - `modo_evidencia` distingue `"offline"` (composición determinista local o fallback), `"mock"` (cliente simulado en pruebas) y `"api_real"` (`langchain_openai.ChatOpenAI` con `OPENAI_API_KEY`).
  - Validado offline con mocks de `ChatOpenAI` en tres escenarios: salida estructurada Pydantic válida (`modo_evidencia="mock"`), cita inexistente (`[MTC-999]` → fallback `"offline"`) y `TimeoutError` (→ fallback `"offline"`).
  - La verificación `respaldo_cita` (`lexica`) valida únicamente existencia del `[ID]` recuperado y solapamiento de términos clave; no sustituye evaluación semántica ni validación con clave OpenAI real.
