# Diccionario de variables, métricas y estados

## 1. Variables tabulares de prioridad vial (`data_sample/tramos_sinteticos.csv`)

| Campo / Función | Tipo / Unidad o categorías | Uso y validación |
|---|---|---|
| `id_tramo` | Texto (`SIM-000` .. `SIM-119`) | Identificador de agrupación para `GroupShuffleSplit` y `StratifiedGroupKFold`. Excluido como predictor. Cada tramo mantiene constante su `tipo_via` y una progresión monotónica de antigüedad. |
| `trafico_diario` | Entero (vehículos/día, `0` a `100000`) | Entrada numérica. En train sintético por vía: `local` `[325, 3076]`, `colectora` `[2373, 7797]`, `arterial` `[5100, 10500]`. |
| `antiguedad_anios` | Entero (años, `0` a `100`) | Entrada numérica desde instalación o renovación. |
| `reparaciones_24m` | Entero (conteo en 24 meses, `0` a `100`) | Entrada numérica de intervenciones recientes. |
| `tipo_via` | Categórica (`local`, `colectora`, `arterial`) | Entrada categórica codificada con `OneHotEncoder(handle_unknown="ignore")` dentro de cada partición. |
| `precipitacion_mm_30d` | Numérico (mm en 30 días, `0.0` a `5000.0`) | Entrada numérica climática. |
| `severidad_inspeccionada` | Entero ordinal (`0` a `3`) | Entrada declarada por inspección (`0 · ninguna`, `1 · baja`, `2 · media`, `3 · alta`). Se preserva sin sobrescribir aunque exista discrepancia visual. |
| `prioridad_validada` | Categórica ordinal (`baja`, `media`, `alta`) | Variable objetivo. En demo proviene de regla sintética con ruido (`Normal(0, 0.55)`); en piloto requiere etiqueta validada por inspección. |
| `es_extrapolacion` | Función booleana (`src/ml/priority.py`) | Indica `True` si `trafico_diario` cae fuera del dominio `[min, max]` (o `[p5, p95]` si `usar_percentiles=True`) observado exclusivamente en `x_train` para `tipo_via` (por ejemplo `500` y `9800` veh/día en `colectora`). |

Los valores faltantes en entradas tabulares reales se imputan dentro del `ColumnTransformer` exclusivamente sobre la partición de entrenamiento (`SimpleImputer`: mediana para numéricas, moda para `tipo_via`).

## 2. Métricas de evaluación ML (`results/ml_demo.json`, `results/ml_subgrupos.csv`)

| Métrica | Definición operativa |
|---|---|
| `recall_alta` | Sensibilidad específica de la clase prioritaria `alta` (`TP_alta / (TP_alta + FN_alta)`). En test para `regresion_logistica`: `0.8095` (`17/21`). |
| `mae_ordinal` | Error absoluto medio asignando orden entero a las clases (`baja=0`, `media=1`, `alta=2`): penaliza `1.0` entre clases adyacentes y `2.0` en errores extremos (`baja` ↔ `alta`). Óptimo = `0.0` (`0.1222` en test para `regresion_logistica`). |
| `macro_f1_clases_presentes` | Macro-F1 promedio calculado únicamente sobre las clases con soporte `> 0` dentro de un subgrupo de test. Complementa a `macro_f1` (calculado sobre las 3 clases) cuando `clases_soporte_cero` no está vacío (como `tipo_via=arterial`, `severidad=0` y `severidad=3`). |

## 3. Campos del corpus documental y evaluación RAG (`data_sample/corpus.json`, `src/rag/`)

| Campo / Taxonomía | Valores / Descripción |
|---|---|
| `id` / `chunk_id` | Identificador único de ficha (ej. `FHWA-B8`, `MTC-410`, `MTC-PRI`) y segmento indexado (`<id>#c0`). |
| `documento` / `edicion` / `seccion` / `pagina` | Norma o manual de origen (`FHWA-HRT-13-092` o `MTC MCV-2014/2016`) y ubicación. En el corte actual, `edicion` y `pagina` figuran como `"pendiente"`. |
| `tipo_contenido` | Origen curado de la ficha: `"parafrasis_documental"` (`10` fichas) o `"regla_equipo"` (`3` fichas: `FHWA-GEN`, `MTC-PRI`, `MTC-SEG`). |
| `verificacion` | Estado de cotejo contra documento original: `"verificado_con_pdf"` o `"pendiente_pdf_original"` (las `13` fichas actuales están en `"pendiente_pdf_original"`). |
| `tema` / `fuente` / `url` / `texto` | Palabras clave de indexación, cita corta, enlace oficial y texto curado mostrado en `ExpedientePreliminar`. |
| Categorías del retriever (`CATEGORIAS_RETRIEVER`) | Orden estricto de evaluación en `src/rag/retriever.py`: `inyeccion_bloqueada` (patrón de prompt injection / extracción de secretos, precede incluso a palabras viales), `fuera_de_dominio` (sin términos del dominio vial), `sin_evidencia` (en dominio vial pero con `max_similaridad < min_similarity=0.08` o `0` fragmentos), `respondida` (en dominio y con fichas `>= 0.08`). |
| `modo_evidencia` | Origen real de la respuesta en `src/rag/assistant.py`: `"offline"` (respuesta local determinista o fallback), `"mock"` (cliente simulado en pruebas) o `"api_real"` (`ChatOpenAI` con `OPENAI_API_KEY`). |
| `respaldo_cita` / `tipo_verificacion_cita` | Verificación automática estrictamente **`lexica`** (no semántica) en `verificar_respaldo_cita_lexico`: comprueba que cada `[ID]` citado esté en los `hits` recuperados y comparta términos clave (sin stopwords) con `hit["texto"]`. Estados posibles: `lexica:cumple`, `lexica:no_aplica_abstencion`, `lexica:abstencion_sin_citas`, `lexica:sin_citas`, `lexica:id_no_recuperado`, `lexica:sin_solapamiento`, `lexica:cita_indebida_en_abstencion`. |

## 4. Estados del flujo LangGraph y expediente (`src/agents/flow.py`, `src/schemas.py`)

| Campo | Valores / Estructura | Descripción |
|---|---|---|
| `estado_final` | `entrada_invalida`, `abstencion_incertidumbre`, `rechazado_humano`, `aprobado` | Estado terminal del grafo LangGraph (`ESTADOS_FINALES`): `entrada_invalida` (corte temprano en `verificar_metadatos`, `0` inferencias), `abstencion_incertidumbre` (incertidumbre conjunta alta, sin revisión aprobable), `rechazado_humano` (`Command(resume=False)`, sin expediente ni descarga), `aprobado` (`Command(resume=True)`, genera `ExpedientePreliminar` validado por Pydantic). |
| `alerta_discrepancia` | Dict o `None` (`activa`, `nivel`, `severidad_inspeccionada`, `severidad_visual_estimada`, `diferencia_absoluta`, `reglas_activadas`, `motivo`) | Evalúa inconsistencias entre `severidad_inspeccionada` declarada y detecciones YOLO (`diferencia_niveles` cuando `\|diff\| >= 2`, `severidad_alta_sin_detecciones`, `severidad_baja_con_bache_confiable`). `nivel` toma `"ninguna"`, `"moderada"` o `"alta"`. Preserva ambas severidades por separado. |
| `severidad_visual_estimada` | Entero ordinal (`0` a `3`) | Severidad visual derivada de detecciones YOLO11n (`_estimar_severidad_visual`) en la escala `0=ninguna`, `1=baja`, `2=media`, `3=alta`, usada únicamente para comparar contra `severidad_inspeccionada` en `alerta_discrepancia`. |
