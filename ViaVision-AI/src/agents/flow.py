"""Grafo LangGraph con estado tipado, validación temprana, incertidumbre, discrepancia y control humano."""
from datetime import datetime, timezone
import math
import operator
import time
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import ValidationError

from src.config import get_logger, load_settings
from src.ml.priority import FEATURES, RANGES, VIA, calcular_prioridad
from src.rag.assistant import answer
from src.rag.retriever import recuperar_normativa
from src.schemas import Coordenadas, ESTADOS_FINALES, ExpedientePreliminar
from src.vision.detector import detectar_danos, read_image

logger = get_logger(__name__)

SEVERITY_LABELS = {
    0: "ninguna",
    1: "baja",
    2: "media",
    3: "alta",
}


class State(TypedDict, total=False):
    image: bytes
    values: dict
    demo: bool
    tramo: str
    question: str
    approved: bool
    entrada_valida: bool
    metadata_ok: bool
    estado_final: str
    mensaje_estado: str
    location: dict
    vision: dict
    priority: dict
    incertidumbre: dict
    alerta_discrepancia: dict | None
    evidence: list
    response: str
    mode: str
    record: dict
    errors: Annotated[list, operator.add]
    warnings: Annotated[list, operator.add]
    trace: Annotated[list, operator.add]
    latencias_ms: Annotated[dict, operator.or_]


def _estimar_severidad_visual(detecciones: list[dict]) -> int:
    """Mapea detecciones YOLO11n a la escala ordinal 0..3 de severidad_inspeccionada.

    Escala coherente con ``severidad_inspeccionada`` (``0=ninguna``, ``1=baja``,
    ``2=media``, ``3=alta``):
    - ``0``: sin detecciones sobre el umbral.
    - ``3``: ``>= 3`` baches, ``>= 2`` baches con confianza ``>= 0.70``, ``>= 1`` bache con
      confianza ``>= 0.50`` y ``>= 3`` hallazgos totales, o ``>= 1`` bache con confianza ``>= 0.80``.
    - ``2``: al menos un bache con confianza ``>= 0.45``, ``>= 2`` baches o ``>= 3`` hallazgos
      con confianza máxima ``>= 0.45``.
    - ``1``: únicamente grietas o hallazgos aislados de baja confianza (``< 0.45``).
    """
    if not detecciones:
        return 0
    confs = [float(d.get("confianza", d.get("conf", 0.0))) for d in detecciones]
    max_conf = max(confs, default=0.0)
    baches = [
        float(d.get("confianza", d.get("conf", 0.0)))
        for d in detecciones
        if "bache" in str(d.get("clase", "")).lower()
    ]
    n_baches = len(baches)
    n_baches_alta_conf = sum(1 for c in baches if c >= 0.70)
    n_baches_conf_05 = sum(1 for c in baches if c >= 0.50)

    if (
        n_baches >= 3
        or n_baches_alta_conf >= 2
        or (n_baches_conf_05 >= 1 and len(detecciones) >= 3)
        or (n_baches >= 1 and max_conf >= 0.80)
    ):
        return 3
    if (n_baches >= 1 and max_conf >= 0.45) or n_baches >= 2 or (len(detecciones) >= 3 and max_conf >= 0.45):
        return 2
    return 1


def evaluar_discrepancia(
    severidad_inspeccionada: int | float,
    detecciones: list[dict] | None,
) -> dict[str, Any]:
    """Evalúa discrepancias entre severidad inspeccionada declarada (0..3) y hallazgos visuales.

    Activa alerta cuando ocurre cualquiera de estas condiciones:
    1. ``|severidad_inspeccionada - severidad_visual_estimada| >= 2``.
    2. ``severidad_inspeccionada`` es alta (``3`` en escala ``0..3``) y ``len(detecciones) == 0``.
    3. ``severidad_inspeccionada`` es baja/nula (``<= 1`` en escala ``0..3``) y hay al menos una
       detección de clase ``"Bache"`` con confianza ``>= 0.5``.

    Mantiene ambas severidades separadas sin sobrescribir ``severidad_inspeccionada``.
    """
    if severidad_inspeccionada is None:
        raise ValueError("severidad_inspeccionada es obligatoria para evaluar discrepancia.")
    sev_insp = int(round(float(severidad_inspeccionada)))
    if not 0 <= sev_insp <= 3:
        raise ValueError("severidad_inspeccionada debe estar en la escala 0..3.")

    items = list(detecciones or [])
    sev_vis = _estimar_severidad_visual(items)
    abs_diff = abs(sev_insp - sev_vis)

    has_bache_conf = any(
        str(d.get("clase", "")).strip().lower() == "bache"
        and float(d.get("confianza", d.get("conf", 0.0))) >= 0.5
        for d in items
    )

    reglas: list[str] = []
    razones: list[str] = []
    if abs_diff >= 2:
        reglas.append("diferencia_niveles")
        razones.append(
            f"diferencia de {abs_diff} niveles entre severidad inspeccionada "
            f"({sev_insp}/3 · {SEVERITY_LABELS[sev_insp]}) y visual estimada "
            f"({sev_vis}/3 · {SEVERITY_LABELS[sev_vis]})"
        )
    if sev_insp >= 3 and len(items) == 0:
        reglas.append("severidad_alta_sin_detecciones")
        razones.append(
            "severidad inspeccionada alta (3/3) declarada sin detecciones visuales sobre el umbral"
        )
    if sev_insp <= 1 and has_bache_conf:
        reglas.append("severidad_baja_con_bache_confiable")
        razones.append(
            f"severidad inspeccionada baja/nula ({sev_insp}/3 · {SEVERITY_LABELS[sev_insp]}) "
            "pese a detectar al menos un Bache con confianza >= 0.50"
        )

    activa = bool(reglas)
    if not activa:
        nivel = "ninguna"
        motivo = (
            f"Consistencia aceptable entre severidad inspeccionada ({sev_insp}/3 · {SEVERITY_LABELS[sev_insp]}) "
            f"y severidad visual estimada ({sev_vis}/3 · {SEVERITY_LABELS[sev_vis]})."
        )
    else:
        if (
            abs_diff >= 2
            or "severidad_alta_sin_detecciones" in reglas
            or (sev_insp == 0 and "severidad_baja_con_bache_confiable" in reglas)
        ):
            nivel = "alta"
        else:
            nivel = "moderada"
        motivo = (
            "Discrepancia detectada: "
            + "; ".join(razones)
            + ". Se conservan ambas severidades por separado para revisión en campo."
        )

    return {
        "activa": activa,
        "nivel": nivel,
        "severidad_inspeccionada": sev_insp,
        "severidad_visual_estimada": sev_vis,
        "diferencia_absoluta": abs_diff,
        "reglas_activadas": reglas,
        "motivo": motivo,
    }


def verificar_metadatos(s: State) -> dict:
    """Valida metadatos mínimos, imagen de entrada y variables tabulares antes de inferir."""
    t0 = time.perf_counter()
    tramo = str(s.get("tramo") or "").strip()
    raw_location = s.get("location")
    errors: list[str] = []
    warnings: list[str] = []

    if not tramo:
        errors.append("El identificador del tramo es obligatorio.")

    if raw_location is not None and not isinstance(raw_location, dict):
        errors.append("La ubicación del tramo debe ser un diccionario válido.")
        location: dict = {}
    else:
        location = raw_location or {}
        if not s.get("demo") and (
            not str(location.get("distrito") or "").strip()
            or not str(location.get("via_o_sector") or "").strip()
        ):
            errors.append("En modo piloto se requiere distrito y vía o sector.")
        coords = location.get("coordenadas")
        if coords is not None:
            try:
                Coordenadas.model_validate(coords)
            except (ValidationError, TypeError, ValueError):
                errors.append(
                    "Coordenadas geográficas inválidas: latitud en [-90, 90] y longitud en [-180, 180]."
                )
        else:
            warnings.append(
                "Inspección sin coordenadas geográficas; se recomienda registrar latitud/longitud."
            )

    raw_image = s.get("image")
    if not isinstance(raw_image, (bytes, bytearray)) or len(raw_image) == 0:
        errors.append("La imagen de entrada es obligatoria y debe entregarse en bytes válidos.")
    else:
        try:
            read_image(bytes(raw_image))
        except ValueError as exc:
            errors.append(f"Imagen de entrada fuera de dimensiones permitidas (32–8000 px): {exc}")
        except OSError:
            errors.append("Imagen de entrada inválida o ilegible: formato de imagen no reconocido.")

    values = s.get("values")
    if not isinstance(values, dict):
        errors.append("Las variables tabulares del tramo ('values') son obligatorias.")
    else:
        missing = [k for k in FEATURES if k not in values]
        if missing:
            errors.append(f"Faltan variables tabulares del tramo: {', '.join(missing)}.")
        else:
            for name, (low, high) in RANGES.items():
                try:
                    val = float(values[name])
                except (TypeError, ValueError):
                    errors.append(f"La variable '{name}' debe ser numérica.")
                    continue
                if math.isnan(val) or math.isinf(val) or not low <= val <= high:
                    errors.append(f"La variable '{name}' debe estar entre {low} y {high}.")
            if values.get("tipo_via") not in VIA:
                errors.append(f"Tipo de vía desconocido: '{values.get('tipo_via')}'.")

    entrada_valida = not errors
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    logger.info("Nodo verificar_metadatos: ok=%s tramo=%s (%.2f ms)", entrada_valida, tramo, ms)

    out: dict[str, Any] = {
        "entrada_valida": entrada_valida,
        "metadata_ok": entrada_valida,
        "errors": errors,
        "warnings": warnings,
        "trace": ["verificar_metadatos"],
        "latencias_ms": {"verificar_metadatos": ms},
    }
    if not entrada_valida:
        out["estado_final"] = "entrada_invalida"
        out["mensaje_estado"] = "Validación de entrada y metadatos fallida: " + " ".join(errors)
    return out


def vision_node(s: State) -> dict:
    t0 = time.perf_counter()
    try:
        res = detectar_danos(s["image"])
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "vision": res,
            "trace": ["detectar_danos"],
            "latencias_ms": {"detectar_danos": ms},
        }
    except (ValueError, OSError, RuntimeError) as exc:
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        logger.warning("Error en detectar_danos: %s", exc)
        return {
            "vision": {"estado": "no evaluable", "danos": [], "incertidumbre_visual": "alta"},
            "trace": ["detectar_danos"],
            "errors": ["No se pudo evaluar la imagen o cargar el detector."],
            "latencias_ms": {"detectar_danos": ms},
        }


def priority_node(s: State) -> dict:
    t0 = time.perf_counter()
    try:
        res = calcular_prioridad(s["values"], s.get("demo", True))
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "priority": res,
            "trace": ["calcular_prioridad"],
            "latencias_ms": {"calcular_prioridad": ms},
        }
    except ValueError as exc:
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        logger.warning("Error en calcular_prioridad: %s", exc)
        return {
            "priority": {},
            "trace": ["calcular_prioridad"],
            "errors": [str(exc)],
            "latencias_ms": {"calcular_prioridad": ms},
        }


def evidence_node(s: State) -> dict:
    t0 = time.perf_counter()
    question = str(s.get("question", "")).strip()[:500]
    vision = s.get("vision") or {}
    priority = s.get("priority") or {}
    location = s.get("location") or {}

    hits = recuperar_normativa(question, detected_damages=vision.get("danos", []))
    response, mode = answer(
        question,
        hits,
        vision=vision,
        priority=priority,
        location=location,
    )
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "evidence": hits,
        "response": response,
        "mode": mode,
        "trace": ["recuperar_normativa"],
        "latencias_ms": {"recuperar_normativa": ms},
    }


def evaluar_incertidumbre(s: State) -> dict:
    """Evalúa incertidumbre conjunta ML + Visión, discrepancias y abstención operativa."""
    t0 = time.perf_counter()
    motivos: list[str] = []
    warnings: list[str] = []

    priority = s.get("priority") or {}
    vision = s.get("vision") or {}
    vis_estado = str(vision.get("estado", ""))

    ml_unc = priority.get("nivel_incertidumbre", "alta")
    vis_unc = vision.get("incertidumbre_visual", "alta")
    if ml_unc == "alta":
        motivos.append(
            f"Margen de probabilidad estrecho en prioridad ({priority.get('margen_probabilidad')})."
        )
    if vis_unc == "alta":
        motivos.append("Confianza visual baja o ausencia de hallazgos sobre el umbral.")
    if not s.get("evidence"):
        motivos.append("Sin respaldo normativo recuperado para la consulta actual.")
    if vis_estado.startswith("no evaluable"):
        motivos.append(f"Módulo visual en estado '{vis_estado}'.")
    if s.get("errors"):
        motivos.extend(str(err) for err in s.get("errors", []))

    if "alta" in (ml_unc, vis_unc) or not s.get("evidence") or vis_estado.startswith("no evaluable"):
        nivel = "alta"
    elif "media" in (ml_unc, vis_unc):
        nivel = "media"
    else:
        nivel = "baja"

    alerta_discrepancia: dict[str, Any] | None = None
    values = s.get("values") or {}
    if "severidad_inspeccionada" in values and not vis_estado.startswith("no evaluable"):
        alerta_discrepancia = evaluar_discrepancia(
            values["severidad_inspeccionada"],
            vision.get("danos", []),
        )
        if alerta_discrepancia["activa"]:
            warnings.append(
                f"Discrepancia ({alerta_discrepancia['nivel']}): severidad inspeccionada "
                f"{alerta_discrepancia['severidad_inspeccionada']}/3 vs visual estimada "
                f"{alerta_discrepancia['severidad_visual_estimada']}/3."
            )

    abstain = (
        nivel == "alta"
        or bool(s.get("errors"))
        or not priority
        or vis_estado.startswith("no evaluable")
    )

    settings = load_settings()
    vis_thr = float((settings.get("vision") or {}).get("uncertainty_confidence_threshold", 0.45))
    ml_thr = float((settings.get("ml") or {}).get("uncertainty_margin_threshold", 0.15))
    rag_thr = float((settings.get("rag") or {}).get("min_similarity", 0.08))

    if abstain:
        warnings.append("Incertidumbre conjunta alta: requiere verificación técnica obligatoria en campo.")

    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    logger.info("Incertidumbre conjunta=%s abstain=%s motivos=%s", nivel, abstain, motivos)

    out: dict[str, Any] = {
        "incertidumbre": {
            "nivel": nivel,
            "ml": ml_unc,
            "vision": vis_unc,
            "motivos": motivos,
            "requiere_verificacion_campo": nivel != "baja",
        },
        "alerta_discrepancia": alerta_discrepancia,
        "warnings": warnings,
        "trace": ["evaluar_incertidumbre"],
        "latencias_ms": {"evaluar_incertidumbre": ms},
    }
    if abstain:
        motivos_txt = " ".join(motivos) if motivos else "Incertidumbre alta o condición no evaluable."
        out["estado_final"] = "abstencion_incertidumbre"
        out["mensaje_estado"] = (
            "Abstención por incertidumbre alta: el sistema no genera ni aprueba expediente preliminar automático. "
            f"Motivos: {motivos_txt} "
            f"Criterio operativo de inspección (confianza visual >= {vis_thr:.2f}, margen de prioridad ML >= {ml_thr:.2f} "
            f"y respaldo normativo >= {rag_thr:.2f}; congruente con la pauta operativa de que la fotografía RGB "
            "no reemplaza medición directa): requiere verificación en campo por un inspector antes de decidir acciones."
        )
    return out


def revision_node(s: State) -> dict:
    t0 = time.perf_counter()
    decision = interrupt(
        {
            "mensaje": "Revisar el expediente preliminar.",
            "tramo": s.get("tramo"),
            "incertidumbre": s.get("incertidumbre"),
            "alerta_discrepancia": s.get("alerta_discrepancia"),
        }
    )
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    approved = decision is True
    logger.info("Revisión humana completada: approved=%s", approved)
    out: dict[str, Any] = {
        "approved": approved,
        "trace": ["revision_humana"],
        "latencias_ms": {"revision_humana": ms},
    }
    if not approved:
        out["estado_final"] = "rechazado_humano"
        out["mensaje_estado"] = (
            "Revisión humana rechazada por el inspector: no se guardó expediente preliminar "
            "ni se habilitó salida aprobada."
        )
    return out


def registrar_inspeccion_preliminar(s: State) -> dict:
    t0 = time.perf_counter()
    latencias = dict(s.get("latencias_ms") or {})
    traza = list(s.get("trace") or []) + ["registrar_inspeccion_preliminar"]
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    latencias["registrar_inspeccion_preliminar"] = ms

    raw_record = {
        "tramo": s["tramo"],
        "ubicacion": s.get("location") or {},
        "fecha_utc": datetime.now(timezone.utc).isoformat(),
        "alcance": "demostración sintética" if s.get("demo", True) else "piloto",
        "danos_detectados": (s.get("vision") or {}).get("danos", []),
        "vision": s["vision"],
        "puntaje_prioridad": (s.get("priority") or {}).get("puntaje", 0.0),
        "prioridad": s["priority"],
        "factores": (s.get("priority") or {}).get("factores", []),
        "evidencia_normativa": s.get("evidence", []),
        "evidencia": s.get("evidence", []),
        "nivel_incertidumbre": (s.get("incertidumbre") or {}).get("nivel", "media"),
        "informe_preliminar": s.get("response", ""),
        "modo_respuesta": s.get("mode", ""),
        "revision_humana": "aprobado para exportar expediente preliminar",
        "traza": traza,
        "latencias_ms": latencias,
        "nota": "Documento de inspección preliminar. No sustituye ensayos estructurales.",
        "estado_final": "aprobado",
        "alerta_discrepancia": s.get("alerta_discrepancia"),
    }
    validated = ExpedientePreliminar.model_validate(raw_record).model_dump()
    logger.info("Expediente preliminar validado (Pydantic) para tramo=%s", s["tramo"])
    return {
        "record": validated,
        "estado_final": "aprobado",
        "mensaje_estado": "Revisión humana aprobada: expediente preliminar validado y listo para exportar.",
        "trace": ["registrar_inspeccion_preliminar"],
        "latencias_ms": {"registrar_inspeccion_preliminar": ms},
    }


def _route_after_metadata(s: State) -> str:
    if s.get("entrada_valida", s.get("metadata_ok")):
        return "prioridad"
    return END


def _can_review(s: State) -> str:
    if (
        s.get("entrada_valida", s.get("metadata_ok"))
        and s.get("priority")
        and not s.get("errors")
        and not (s.get("vision") or {}).get("estado", "").startswith("no evaluable")
        and (s.get("incertidumbre") or {}).get("nivel") != "alta"
        and s.get("estado_final") != "abstencion_incertidumbre"
    ):
        return "revision"
    return END


def graph():
    builder = StateGraph(State)
    nodes = [
        ("verificar_metadatos", verificar_metadatos),
        ("prioridad", priority_node),
        ("vision", vision_node),
        ("evidencia", evidence_node),
        ("incertidumbre", evaluar_incertidumbre),
        ("revision", revision_node),
        ("registro", registrar_inspeccion_preliminar),
    ]
    for name, fn in nodes:
        builder.add_node(name, fn)

    builder.add_edge(START, "verificar_metadatos")
    builder.add_conditional_edges(
        "verificar_metadatos",
        _route_after_metadata,
        {"prioridad": "prioridad", END: END},
    )
    builder.add_edge("prioridad", "vision")
    builder.add_edge("vision", "evidencia")
    builder.add_edge("evidencia", "incertidumbre")
    builder.add_conditional_edges("incertidumbre", _can_review, {"revision": "revision", END: END})
    builder.add_conditional_edges(
        "revision",
        lambda s: "registro" if s.get("approved") else END,
        {"registro": "registro", END: END},
    )
    builder.add_edge("registro", END)
    return builder.compile(checkpointer=InMemorySaver())


def ejecutar_flujo_con_traza(
    workflow: Any,
    initial_state: dict[str, Any],
    config: dict[str, Any],
    *,
    resume_decision: bool | None = None,
) -> dict[str, Any]:
    """Ejecuta un flujo LangGraph capturando la secuencia real de nodos vía stream_mode='updates'."""
    nodos_stream: list[str] = []
    for chunk in workflow.stream(initial_state, config, stream_mode="updates"):
        for node_name in chunk:
            nodos_stream.append(str(node_name))

    snapshot = workflow.get_state(config)
    interrupted = bool(snapshot.tasks and any(t.interrupts for t in snapshot.tasks))
    if interrupted and resume_decision is not None:
        for chunk in workflow.stream(Command(resume=resume_decision), config, stream_mode="updates"):
            for node_name in chunk:
                nodos_stream.append(str(node_name))
        snapshot = workflow.get_state(config)

    final_state = dict(snapshot.values)
    nodos_ejecutados = [n for n in nodos_stream if n != "__interrupt__"]
    return {
        "nodos_stream": nodos_stream,
        "nodos_ejecutados": nodos_ejecutados,
        "estado": final_state,
    }


__all__ = [
    "ESTADOS_FINALES",
    "SEVERITY_LABELS",
    "State",
    "ejecutar_flujo_con_traza",
    "evaluar_discrepancia",
    "evaluar_incertidumbre",
    "evidence_node",
    "graph",
    "priority_node",
    "registrar_inspeccion_preliminar",
    "revision_node",
    "verificar_metadatos",
    "vision_node",
]
