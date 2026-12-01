"""Componentes reutilizables y ejecutivos de la interfaz Streamlit para VíaVision AI."""
from functools import lru_cache
from html import escape
import json
from pathlib import Path
from typing import Any

from PIL import ImageDraw
from pydantic import BaseModel
import streamlit as st

from src.config import ROOT
from src.rag.assistant import answer
from src.rag.retriever import recuperar_normativa
from src.ui.styles import badge_class
from src.vision.detector import read_image
from src.vision.evaluator import tabla_por_umbral

_SEVERITY_LABELS = {0: "ninguna", 1: "baja", 2: "media", 3: "alta"}
_DEFAULT_DEMO_SAMPLES = ["tramo-ejemplo.jpg", "fhwa-bache.jpg"]


@lru_cache(maxsize=4)
def _load_demo_manifest(manifest_str: str, mtime_ns: int) -> dict[str, Any]:
    del mtime_ns
    return json.loads(Path(manifest_str).read_text(encoding="utf-8"))


def _get_demo_manifest() -> dict[str, Any]:
    path = ROOT / "data_sample" / "vision_demo_manifest.json"
    if not path.is_file():
        return {"muestras": []}
    return _load_demo_manifest(str(path), path.stat().st_mtime_ns)


def listar_muestras_demo() -> list[str]:
    """Devuelve la lista ordenada de imágenes de muestra registradas en el manifest demo."""
    muestras = _get_demo_manifest().get("muestras") or []
    names = [str(m["imagen"]) for m in muestras if m.get("imagen")]
    return names or list(_DEFAULT_DEMO_SAMPLES)


def cargar_muestra(nombre: str) -> bytes:
    """Carga los bytes de una imagen de muestra desde data_sample/."""
    clean = Path(str(nombre)).name
    if not clean or clean != str(nombre):
        raise ValueError(f"Nombre de muestra inválido: {nombre!r}")
    path = ROOT / "data_sample" / clean
    if not path.is_file():
        raise FileNotFoundError(f"No existe la imagen de muestra: {path}")
    return path.read_bytes()


def render_hero() -> None:
    """Renderiza la cabecera institucional UNT Grupo 11."""
    st.markdown(
        """
        <div class="vv-hero">
            <div class="vv-hero-kicker">Universidad Nacional de Trujillo · Ingeniería de Sistemas · Grupo 11 · Provincia de Trujillo</div>
            <h1 class="vv-hero-title">VíaVision AI</h1>
            <p class="vv-hero-sub">
                Plataforma integrada de inspección vial: detección de deterioros (YOLO11n),
                priorización tabular explicable (ML), evidencia normativa verificable (RAG) y control humano (LangGraph).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> tuple[bool, str, str, str, dict, bool]:
    """Renderiza la barra lateral con modo, identificación y ubicación en Trujillo."""
    with st.sidebar:
        st.header("Tramo vial")
        mode = st.radio("Modo", ["Demostración", "Piloto con datos validados"])
        demo = mode == "Demostración"
        tramo = st.text_input("Identificador", "PILOTO-01", max_chars=50)
        st.caption("Provincia de Trujillo · La Libertad · Grupo 11")
        district = st.text_input(
            "Distrito",
            "Trujillo" if demo else "",
            max_chars=80,
            key=f"district_{demo}",
        ).strip()
        road = st.text_input(
            "Vía o sector",
            "Tramo simulado" if demo else "",
            max_chars=120,
            key=f"road_{demo}",
        ).strip()

        coordinates = None
        if st.checkbox("Añadir coordenadas de inspección"):
            lat = st.number_input(
                "Latitud",
                min_value=-90.0,
                max_value=90.0,
                value=-8.1117 if demo else None,
                format="%.6f",
                key=f"lat_{demo}",
            )
            lon = st.number_input(
                "Longitud",
                min_value=-180.0,
                max_value=180.0,
                value=-79.0289 if demo else None,
                format="%.6f",
                key=f"lon_{demo}",
            )
            if lat is not None and lon is not None:
                coordinates = {"latitud": lat, "longitud": lon}
            else:
                st.caption("Completa ambas coordenadas para incluirlas.")

        validado_exists = (ROOT / "models" / "validado.joblib").is_file()
        model_ready = demo or validado_exists
        if not validado_exists and demo:
            st.caption("Modo Piloto deshabilitado: falta `models/validado.joblib`.")
        if not model_ready:
            st.warning(
                "Modo Piloto deshabilitado: no se encontró `models/validado.joblib`. Ejecuta "
                "`python -m scripts.train_ml --csv data_private/tramos.csv` antes de usar modo piloto."
            )

        location = {
            "departamento": "La Libertad",
            "provincia": "Trujillo",
            "distrito": district,
            "via_o_sector": road,
            "coordenadas": coordinates,
            "origen": "simulado" if demo else "declarado por el usuario",
        }
    return demo, tramo, district, road, location, model_ready


def render_priority_details(preview: dict) -> None:
    """Muestra por separado puntaje por regla, probabilidad del modelo, incertidumbre y factores."""
    puntaje = preview.get("puntaje", "N/D")
    clase = str(preview.get("clase", "N/D")).capitalize()
    st.markdown(
        f'<div class="vv-ml-section-title">Puntaje de prioridad (regla, 0–100)</div>'
        f'<div><strong>{escape(str(puntaje))}/100</strong> · Clase estimada: <code>{escape(clase)}</code></div>',
        unsafe_allow_html=True,
    )

    is_synthetic = preview.get("origen", "entrenamiento sintético") == "entrenamiento sintético"
    prob_title = (
        "Probabilidad del modelo (sintético, no calibrada)"
        if is_synthetic
        else "Probabilidad del modelo (validado, no calibrada)"
    )
    st.markdown(f'<div class="vv-ml-section-title">{escape(prob_title)}</div>', unsafe_allow_html=True)
    probs = preview.get("probabilidades", {})
    cols = st.columns(3)
    for col, cls in zip(cols, ("baja", "media", "alta")):
        p = float(probs.get(cls, 0.0))
        with col:
            st.progress(min(max(p, 0.0), 1.0), text=f"{cls.capitalize()}: {p:.1%}")

    unc = preview.get("nivel_incertidumbre", "media")
    st.markdown(
        f'<div class="vv-ml-section-title">Incertidumbre</div>'
        f'<span class="{badge_class(unc)}">Incertidumbre ML: {escape(unc.upper())}</span> '
        f'<span class="vv-kpi-foot">Margen={preview.get("margen_probabilidad", 0):.2f} · '
        f'Entropía={preview.get("entropia_normalizada", 0):.2f}</span>',
        unsafe_allow_html=True,
    )
    factores = preview.get("factores", [])
    if factores:
        chips = "".join(f'<span class="vv-chip">{escape(f)}</span>' for f in factores)
        st.markdown(f'<div class="vv-chips">{chips}</div>', unsafe_allow_html=True)


def render_kpi_strip(result: dict) -> None:
    """Renderiza una franja ejecutiva de 4 tarjetas KPI para el tramo analizado."""
    prio = result.get("priority") or {}
    vis = result.get("vision") or {}
    unc = result.get("incertidumbre") or {}
    latencias = result.get("latencias_ms") or {}

    clase_raw = str(prio.get("clase", "N/D"))
    clase = clase_raw.capitalize()
    puntaje = prio.get("puntaje", "N/D")
    probs = prio.get("probabilidades") or {}
    prob_clase = float(probs.get(clase_raw.lower(), max(probs.values(), default=0.0))) if probs else 0.0
    is_synthetic = prio.get("origen", "entrenamiento sintético") == "entrenamiento sintético"
    prob_label = (
        "Probabilidad del modelo (sintético, no calibrada)"
        if is_synthetic
        else "Probabilidad del modelo (validado, no calibrada)"
    )

    danos = vis.get("danos", [])
    total_ms = round(sum(latencias.values()), 1) if latencias else 0.0
    unc_lvl = str(unc.get("nivel", "media"))
    vis_unc = str(vis.get("incertidumbre_visual", "media"))
    n_hits = len(result.get("evidence", []))

    st.markdown(
        f"""
        <div class="vv-kpi-grid">
            <div class="vv-kpi-card">
                <div class="vv-kpi-label">Puntaje de prioridad (regla, 0–100)</div>
                <div class="vv-kpi-value">{escape(clase)} · {escape(str(puntaje))}/100</div>
                <span class="{badge_class(clase)}">{escape(prio.get("origen", "ML"))}</span>
                <div class="vv-kpi-foot" style="margin-top:0.3rem;">{escape(prob_label)}: {prob_clase:.1%}</div>
            </div>
            <div class="vv-kpi-card">
                <div class="vv-kpi-label">Hallazgos YOLO11n</div>
                <div class="vv-kpi-value">{len(danos)} deterioro(s)</div>
                <span class="{badge_class(vis_unc)}">Incert. visual: {escape(vis_unc)}</span>
            </div>
            <div class="vv-kpi-card">
                <div class="vv-kpi-label">Incertidumbre</div>
                <div class="vv-kpi-value">{escape(unc_lvl.capitalize())}</div>
                <span class="vv-badge vv-badge-info">{n_hits} fuente(s) RAG</span>
            </div>
            <div class="vv-kpi-card">
                <div class="vv-kpi-label">Latencia LangGraph</div>
                <div class="vv-kpi-value">{total_ms} ms</div>
                <span class="vv-kpi-foot">{len(result.get("trace", []))} nodos ejecutados</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_timeline(result: dict) -> None:
    """Renderiza una línea de tiempo visual con los nodos ejecutados y su latencia."""
    latencias = result.get("latencias_ms", {})
    trace = result.get("trace", [])
    items_html = []
    for idx, name in enumerate(trace, 1):
        ms = latencias.get(name)
        ms_txt = f"{ms} ms" if ms is not None else "—"
        items_html.append(
            f'<div class="vv-step">'
            f'  <div class="vv-step-left">'
            f'    <span class="vv-step-idx">{idx}</span>'
            f'    <span class="vv-step-name">{escape(str(name))}</span>'
            f'  </div>'
            f'  <span class="vv-step-ms">{escape(ms_txt)}</span>'
            f'</div>'
        )
    st.markdown(f'<div class="vv-timeline">{"".join(items_html)}</div>', unsafe_allow_html=True)


def render_status_banner(result: dict) -> None:
    """Muestra claramente el estado del flujo LangGraph (pendiente o uno de los 4 estados finales)."""
    estado = result.get("estado_final")
    msg = str(result.get("mensaje_estado") or "").strip()

    if estado == "entrada_invalida":
        st.error(
            "**Estado del flujo: `entrada_invalida`** — "
            "No se ejecutó la inferencia ni se generó expediente debido a errores en los datos o metadatos de entrada."
        )
    elif estado == "abstencion_incertidumbre":
        st.warning(
            "**Estado del flujo: `abstencion_incertidumbre`** — "
            + (
                msg
                or "Incertidumbre alta: requiere verificación en campo por un inspector antes de emitir expediente."
            )
        )
    elif estado == "rechazado_humano":
        st.error(
            "**Estado del flujo: `rechazado_humano`** — "
            + (
                msg
                or "Revisión rechazada por el inspector: no se guardó expediente ni hay descarga disponible."
            )
        )
    elif estado == "aprobado":
        st.success(
            "**Estado del flujo: `aprobado`** — "
            + (msg or "Revisión humana aprobada; expediente preliminar validado.")
        )
    elif result.get("__interrupt__") and not result.get("record"):
        st.info(
            "**Estado del flujo: pendiente de revisión humana** — "
            "El grafo está pausado en `interrupt` esperando aprobación o rechazo del inspector."
        )


def render_discrepancy_alert(result: dict) -> None:
    """Muestra la alerta interpretable de discrepancia cuando está activa, preservando ambas severidades."""
    alerta = result.get("alerta_discrepancia")
    if not isinstance(alerta, dict) or not alerta.get("activa"):
        return

    sev_insp = alerta.get("severidad_inspeccionada", "N/D")
    sev_vis = alerta.get("severidad_visual_estimada", "N/D")
    nivel = str(alerta.get("nivel", "moderada")).upper()
    motivo = str(alerta.get("motivo") or "")
    st.warning(
        f"**Alerta de discrepancia ({escape(nivel)})** — "
        f"Severidad inspeccionada declarada: **{escape(str(sev_insp))}/3** | "
        f"Severidad visual estimada (YOLO): **{escape(str(sev_vis))}/3**.\n\n"
        f"{motivo}"
    )


def render_evidence_and_trace(result: dict) -> None:
    """Muestra la respuesta principal, las fichas normativas y la traza visual LangGraph."""
    st.markdown("**Respuesta fundamentada del sistema**")
    st.markdown(result.get("response", "Sin respuesta generada para esta ejecución."))
    st.caption(f"Modo de respuesta: {result.get('mode', 'N/D')}")

    evidence = result.get("evidence", [])
    if evidence:
        st.markdown("**Fuentes normativas recuperadas**")
        for item in evidence:
            meta = f"{item.get('documento', '')} · {item.get('seccion', '')} · sim={item.get('similaridad', 0):.3f}"
            with st.expander(f"{item['id']} · {item['fuente']} ({meta})"):
                st.write(item["texto"])
                st.link_button("Consultar fuente original", item["url"])

    total_ms = round(sum((result.get("latencias_ms") or {}).values()), 2)
    with st.expander(f"Traza del agente ({total_ms} ms)", expanded=True):
        render_timeline(result)


def render_chat_panel(result: dict, location: dict) -> None:
    """Panel de chatbot contextual multi-turno sobre el tramo analizado (fuera de tabs)."""
    st.subheader("Asistente contextual multi-turno")
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {
                "role": "assistant",
                "content": result.get("response", "Sin respuesta previa disponible."),
                "mode": result.get("mode", ""),
            }
        ]

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg.get("mode"):
                st.caption(msg["mode"])

    follow_up = st.chat_input(
        "Consulta adicional sobre este tramo o normativa (ej. ¿En qué sección se sustenta la prioridad?)"
    )
    if follow_up and follow_up.strip():
        clean_q = follow_up.strip()[:500]
        st.session_state.chat_history.append({"role": "user", "content": clean_q})
        hits = recuperar_normativa(
            clean_q,
            detected_damages=result.get("vision", {}).get("danos", []),
        )
        resp, mode = answer(
            clean_q,
            hits,
            vision=result.get("vision"),
            priority=result.get("priority"),
            location=location,
        )
        st.session_state.chat_history.append({"role": "assistant", "content": resp, "mode": mode})
        st.rerun()


def preparar_evidencia_visual(
    raw: bytes,
    vision: dict | None,
    sample_name: str | None = None,
) -> dict[str, Any]:
    """Construye imagen PIL anotada (GT verde, predicción naranja) y metadatos de evidencia visual."""
    vis = vision or {}
    pred_boxes = list(vis.get("danos") or [])
    umbral = float(vis.get("umbral_confianza", 0.25))

    manifest = _get_demo_manifest()
    muestra = next(
        (m for m in (manifest.get("muestras") or []) if sample_name and m.get("imagen") == sample_name),
        None,
    )

    image = read_image(raw)
    draw = ImageDraw.Draw(image)
    stroke_w = max(2, image.width // 180)

    if muestra is not None:
        es_demo = True
        gt_boxes = list(muestra.get("cajas") or [])
        fuente = str(muestra.get("procedencia") or muestra.get("calle") or sample_name)
        for item in gt_boxes:
            x1, y1, x2, y2 = [int(v) for v in item["caja"]]
            gt_rect = [
                max(0, x1 - 2),
                max(0, y1 - 2),
                min(image.width - 1, x2 + 2),
                min(image.height - 1, y2 + 2),
            ]
            draw.rectangle(gt_rect, outline="#22C55E", width=stroke_w)
            draw.text(
                (x1, max(y1 - 14, 0)),
                f"GT: {item['clase']}",
                fill="#22C55E",
                stroke_width=2,
                stroke_fill="black",
            )
    else:
        es_demo = False
        gt_boxes = []
        fuente = "Foto subida por usuario"

    for item in pred_boxes:
        x1, _, _, y2 = [int(v) for v in item["caja"]]
        conf = float(item.get("confianza", 0.0))
        draw.rectangle([int(v) for v in item["caja"]], outline="#F97316", width=stroke_w)
        draw.text(
            (x1, min(y2 + 2, max(0, image.height - 14))),
            f"Pred: {item['clase']} {conf:.0%}",
            fill="#F97316",
            stroke_width=2,
            stroke_fill="black",
        )

    if es_demo:
        rows = tabla_por_umbral([{"cajas": gt_boxes}], [pred_boxes], umbrales=(umbral,), iou_umbral=0.5)
        micro = next(r for r in rows if r["clase"] == "micro_global")
        tp, fp, fn = int(micro["tp"]), int(micro["fp"]), int(micro["fn"])
        conteo = {"tp": tp, "fp": fp, "fn": fn}
        partes = [
            f"Comparación contra GT a IoU >= 0.50 y umbral {umbral:.2f}: "
            f"TP={tp}, FP={fp}, FN={fn} (GT={len(gt_boxes)}, Predicciones={len(pred_boxes)})."
        ]
        diag = muestra.get("diagnostico") or {}
        thr_key = f"{umbral:.2f}"
        por_umbral = diag.get("por_umbral") or {}
        if thr_key in por_umbral and por_umbral[thr_key].get("fallo_operativo"):
            partes.append(f"Diagnóstico operativo ({thr_key}): {por_umbral[thr_key]['fallo_operativo']}.")
        if muestra.get("nota"):
            partes.append(str(muestra["nota"]))
        explicacion = " ".join(partes)
    else:
        conteo = None
        explicacion = (
            f"Solo evidencia disponible, sin GT para comparar cajas (imagen cargada por usuario). "
            f"Detecciones emitidas sobre umbral {umbral:.2f}: {len(pred_boxes)}."
        )

    return {
        "imagen": image,
        "es_demo": es_demo,
        "sample_name": sample_name,
        "umbral": umbral,
        "fuente": fuente,
        "leyenda": "Verde = GT · Naranja = Predicción",
        "gt_boxes": gt_boxes,
        "pred_boxes": pred_boxes,
        "conteo": conteo,
        "explicacion": explicacion,
    }


@st.dialog("Evidencia visual del tramo", width="large")
def mostrar_dialogo_evidencia(evidencia: dict[str, Any]) -> None:
    """Abre el diálogo modal de evidencia visual sin recalcular el flujo ni mutar session_state."""
    st.markdown(
        '<div class="vv-legend">'
        '<span><span class="vv-legend-dot" style="background:#22C55E;"></span>Verde = GT</span>'
        '<span><span class="vv-legend-dot" style="background:#F97316;"></span>Naranja = Predicción</span>'
        "</div>",
        unsafe_allow_html=True,
    )
    st.image(evidencia["imagen"], caption=evidencia["leyenda"], width="stretch")
    st.markdown(f"**Umbral aplicado:** `{evidencia['umbral']:.2f}`")
    st.markdown(f"**Fuente / procedencia:** {evidencia['fuente']}")
    if evidencia.get("conteo") is not None:
        c = evidencia["conteo"]
        st.markdown(
            f"**Resumen IoU ≥ 0.50:** TP = `{c['tp']}` · FP = `{c['fp']}` · FN = `{c['fn']}`"
        )
    st.info(evidencia["explicacion"])


def expediente_a_markdown(exp: BaseModel | dict[str, Any]) -> str:
    """Convierte un ExpedientePreliminar (modelo Pydantic o dict) en una ficha legible Markdown."""
    data = exp.model_dump() if isinstance(exp, BaseModel) else dict(exp)
    ubic = data.get("ubicacion") or {}
    prio = data.get("prioridad") or {}
    vis = data.get("vision") or {}
    variables = prio.get("variables") or {}
    alerta = data.get("alerta_discrepancia") or {}
    evidencia = data.get("evidencia_normativa") or data.get("evidencia") or []
    danos = data.get("danos_detectados") or vis.get("danos") or []

    coords = ubic.get("coordenadas")
    coords_txt = (
        f"({coords.get('latitud')}, {coords.get('longitud')})"
        if isinstance(coords, dict) and coords.get("latitud") is not None
        else "No registradas"
    )

    sev_insp = variables.get("severidad_inspeccionada")
    if sev_insp is not None:
        sev_insp_num = int(sev_insp)
        sev_insp_txt = f"{sev_insp_num}/3 ({_SEVERITY_LABELS.get(sev_insp_num, 'N/D')})"
    else:
        sev_insp_txt = "N/D"

    sev_vis = alerta.get("severidad_visual_estimada")
    if sev_vis is not None:
        sev_vis_num = int(sev_vis)
        sev_vis_txt = f"{sev_vis_num}/3 ({_SEVERITY_LABELS.get(sev_vis_num, 'N/D')})"
    else:
        sev_vis_txt = "N/D (sin evaluación de discrepancia adjunta)"

    puntaje = data.get("puntaje_prioridad", prio.get("puntaje", "N/D"))
    clase_prio = str(prio.get("clase", "N/D")).capitalize()
    incert = data.get("nivel_incertidumbre", prio.get("nivel_incertidumbre", "N/D"))

    lines = [
        f"# Ficha Técnica de Inspección Vial — {data.get('tramo', 'N/D')}",
        "",
        f"- **ID de tramo:** {data.get('tramo', 'N/D')}",
        f"- **Estado final:** `{data.get('estado_final', 'aprobado')}`",
        f"- **Revisión humana:** {data.get('revision_humana', 'N/D')}",
        f"- **Fecha (UTC):** {data.get('fecha_utc', 'N/D')}",
        f"- **Alcance:** {data.get('alcance', 'N/D')}",
        (
            f"- **Ubicación:** {ubic.get('departamento', 'La Libertad')} / "
            f"{ubic.get('provincia', 'Trujillo')} / {ubic.get('distrito', 'N/D')} — "
            f"{ubic.get('via_o_sector', 'N/D')} (Coordenadas: {coords_txt})"
        ),
        "",
        "## Prioridad (ML)",
        f"- **Puntaje de prioridad (regla, 0–100):** {puntaje}/100",
        f"- **Clase estimada:** {clase_prio}",
        f"- **Incertidumbre:** {incert} (margen={prio.get('margen_probabilidad', 'N/D')}, entropía={prio.get('entropia_normalizada', 'N/D')})",
        f"- **Origen del modelo:** {prio.get('origen', 'N/D')}",
    ]

    factores = data.get("factores") or prio.get("factores") or []
    if factores:
        lines.append("- **Factores explicativos:**")
        lines.extend(f"  - {f}" for f in factores)

    lines.extend(
        [
            "",
            "## Severidades y Alertas",
            f"- **Severidad declarada por inspección:** {sev_insp_txt}",
            f"- **Severidad visual estimada (YOLO11n):** {sev_vis_txt}",
        ]
    )
    if isinstance(alerta, dict) and alerta.get("activa"):
        reglas = ", ".join(alerta.get("reglas_activadas") or []) or "N/D"
        lines.append(
            f"- **Alerta de discrepancia ACTIVA ({str(alerta.get('nivel', 'moderada')).upper()}):** "
            f"{alerta.get('motivo', '')} (Reglas: {reglas})"
        )
    else:
        lines.append("- **Alerta de discrepancia:** Ninguna alerta activa.")

    lines.extend(
        [
            "",
            "## Hallazgos Visuales (YOLO11n)",
            f"- **Estado visual:** {vis.get('estado', 'N/D')}",
            f"- **Umbral de confianza:** {vis.get('umbral_confianza', 'N/D')}",
            f"- **Incertidumbre visual:** {vis.get('incertidumbre_visual', 'N/D')}",
        ]
    )
    if danos:
        for idx, d in enumerate(danos, 1):
            lines.append(
                f"  {idx}. `{d.get('clase', 'N/D')}` · confianza={float(d.get('confianza', 0.0)):.1%} · caja={d.get('caja')}"
            )
    else:
        lines.append("- Sin deterioros detectados sobre el umbral.")

    lines.extend(["", "## Citas Normativas (RAG)"])
    if evidencia:
        for item in evidencia:
            lines.append(
                f"- **[{item.get('id', 'N/D')}]** {item.get('fuente', 'N/D')} "
                f"({item.get('documento', '')} · {item.get('seccion', '')} · sim={float(item.get('similaridad', 0.0)):.3f}): "
                f"{item.get('texto', '')} — Fuente: {item.get('url', '')}"
            )
    else:
        lines.append("- Sin citas normativas recuperadas.")

    lines.extend(
        [
            "",
            "## Informe Preliminar y Trazabilidad",
            f"- **Modo de respuesta:** {data.get('modo_respuesta', 'N/D')}",
            "",
            str(data.get("informe_preliminar") or "Sin informe preliminar."),
            "",
            f"- **Traza LangGraph:** `{' -> '.join(data.get('traza') or [])}`",
            f"- **Nota:** {data.get('nota', '')}",
        ]
    )
    return "\n".join(lines)


def render_approval_and_download(result: dict, on_approve, on_reject=None) -> None:
    """Panel destacado de revisión humana obligatorio antes de exportar expediente."""
    vision = result.get("vision") or {}
    estado_final = result.get("estado_final")
    ready = (
        estado_final not in {"entrada_invalida", "abstencion_incertidumbre", "rechazado_humano"}
        and bool(result.get("__interrupt__"))
        and bool(result.get("priority"))
        and not result.get("errors")
        and not vision.get("estado", "").startswith("no evaluable")
        and (result.get("incertidumbre") or {}).get("nivel") != "alta"
    )
    if ready and not result.get("record"):
        st.markdown(
            """
            <div class="vv-review-pending">
                <div class="vv-review-title">Control Humano Obligatorio (LangGraph interrupt)</div>
                <p class="vv-review-desc">
                    El expediente preliminar permanece bloqueado hasta confirmar la revisión técnica del inspector.
                    Este sistema no emite órdenes de obra automáticas.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        col_approve, col_reject = st.columns(2)
        with col_approve:
            if st.button("Aprobar y preparar expediente preliminar"):
                on_approve()
                st.rerun()
        with col_reject:
            if on_reject is not None and st.button("Rechazar revisión"):
                on_reject()
                st.rerun()

    if estado_final == "abstencion_incertidumbre" and not result.get("record"):
        st.info(
            "La exportación está deshabilitada por abstención ante incertidumbre alta. "
            "Se requiere verificación presencial en campo por un inspector."
        )

    if estado_final == "rechazado_humano" and not result.get("record"):
        st.info(
            "El expediente fue rechazado en la revisión humana; no se guardó archivo ni se habilitó descarga."
        )

    if result.get("record") and estado_final not in {"entrada_invalida", "abstencion_incertidumbre", "rechazado_humano"}:
        record = result["record"]
        st.markdown(
            """
            <div class="vv-review-approved">
                <div class="vv-review-title">Revisión aprobada · Expediente preliminar validado (Pydantic)</div>
                <p class="vv-review-desc">
                    Flujo LangGraph reanudado correctamente. Puedes descargar el expediente técnico en JSON o su ficha legible en Markdown.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        col_json, col_md = st.columns(2)
        with col_json:
            st.download_button(
                "Descargar expediente (.json)",
                json.dumps(record, ensure_ascii=False, indent=2),
                file_name="expediente-viavision.json",
                mime="application/json",
                type="primary",
            )
        with col_md:
            st.download_button(
                "Ficha legible (.md)",
                expediente_a_markdown(record),
                file_name="ficha-viavision.md",
                mime="text/markdown",
                type="secondary",
            )
