"""Aplicación principal Streamlit de VíaVision AI (Grupo 11 · UNT)."""
import hashlib
import json
from uuid import uuid4

from dotenv import load_dotenv
from langgraph.types import Command
import streamlit as st

from src.agents.flow import graph
from src.config import ROOT, get_logger
from src.ml.priority import (
    VIA,
    calcular_prioridad,
    es_extrapolacion,
    obtener_rango_trafico_train,
)
from src.ui import (
    components as ui_components,
    inject_styles,
    render_approval_and_download,
    render_chat_panel,
    render_discrepancy_alert,
    render_evidence_and_trace,
    render_hero,
    render_kpi_strip,
    render_priority_details,
    render_sidebar,
    render_status_banner,
    render_timeline,
)
from src.vision.detector import draw_boxes

load_dotenv()
logger = get_logger(__name__)

st.set_page_config(page_title="VíaVision AI · Grupo 11", page_icon="🛣️", layout="wide")
inject_styles()
render_hero()

demo, tramo, district, road, location, model_ready = render_sidebar()

if demo:
    st.info(
        "Modo Demostración activo. El tramo y la prioridad provienen de entrenamiento sintético; "
        "la imagen incluida procede de un conjunto externo a Trujillo."
    )

def _warn_if_extrapolation(road_type: str, traffic: float | int, modo_demo: bool) -> None:
    """Muestra aviso visible si el tráfico queda fuera del dominio observado en entrenamiento."""
    try:
        if es_extrapolacion(road_type, traffic, modo_demo=modo_demo):
            bounds = obtener_rango_trafico_train(road_type, modo_demo=modo_demo)
            rango_txt = (
                f" [{bounds['min']:.0f}, {bounds['max']:.0f}] veh/día"
                if bounds
                else ""
            )
            st.warning(
                f"Extrapolación de tráfico detectada: `{int(traffic)} veh/día` en vía `{road_type}` "
                f"está fuera del rango observado en el entrenamiento{rango_txt}. "
                "Interpreta la prioridad y sus probabilidades con cautela."
            )
    except ValueError:
        pass


left, right = st.columns(2, gap="large")
with left:
    st.subheader("Imagen de la vía")
    upload = st.file_uploader("Carga JPG, PNG o WebP", type=["jpg", "jpeg", "png", "webp"])
    use_sample = st.checkbox(
        "Usar foto de demostración",
        value=demo,
        disabled=not demo,
        key=f"use_sample_{demo}",
    )
    sample_options = ui_components.listar_muestras_demo()
    selected_sample = st.selectbox(
        "Imagen de muestra",
        sample_options,
        index=0,
        disabled=not (demo and use_sample),
        key=f"sample_image_{demo}",
    )
    if upload:
        raw = upload.getvalue()
        sample_name = None
    elif demo and use_sample:
        sample_name = selected_sample
        try:
            raw = ui_components.cargar_muestra(sample_name)
        except (OSError, ValueError):
            raw = None
            st.warning(f"No se pudo cargar la muestra '{sample_name}'.")
    else:
        raw = None
        sample_name = None

    if raw is not None:
        preview_img = None
        try:
            preview_img = draw_boxes(raw, [])
        except (OSError, ValueError):
            st.warning(
                "No se pudo previsualizar la imagen; al analizar se validará la entrada en el flujo."
            )
        if preview_img is not None:
            st.image(preview_img, caption="Imagen de entrada", width="stretch")

with right:
    st.subheader("Datos para estimar prioridad")
    traffic = st.slider("Tráfico diario (vehículos)", 0, 100000, 6500, step=100)
    age = st.number_input("Antigüedad del pavimento (años)", 0, 100, 14)
    repairs = st.slider("Reparaciones en los últimos 24 meses", 0, 100, 3)
    road_type = st.selectbox("Tipo de vía", VIA, index=1)
    rain = st.number_input("Precipitación en 30 días (mm)", 0.0, 5000.0, 25.0)
    severity = st.selectbox(
        "Severidad declarada por inspección",
        [0, 1, 2, 3],
        index=2,
        format_func=lambda x: ["0 · ninguna", "1 · baja", "2 · media", "3 · alta"][x],
    )
    values = dict(
        trafico_diario=traffic,
        antiguedad_anios=age,
        reparaciones_24m=repairs,
        tipo_via=road_type,
        precipitacion_mm_30d=rain,
        severidad_inspeccionada=severity,
    )
    if not model_ready:
        st.warning(
            "Modo Piloto deshabilitado: no se encontró `models/validado.joblib`. "
            "Entrena un modelo validado antes de estimar o analizar en modo piloto."
        )
    else:
        try:
            preview = calcular_prioridad(values, demo)
            st.metric("Prioridad estimada", preview["clase"].capitalize(), f"{preview['puntaje']}/100")
            _warn_if_extrapolation(road_type, traffic, demo)
            render_priority_details(preview)
        except ValueError as exc:
            st.warning(str(exc))

st.subheader("Consulta técnica y ejecución integrada")
question = st.text_input(
    "Pregunta sobre la inspección",
    "¿Qué debo medir en un bache?",
    max_chars=500,
)
signature = (
    hashlib.sha256(raw).hexdigest() if raw else None,
    sample_name,
    tuple(values.items()),
    demo,
    tramo,
    question,
    location,
)


_ANALYSIS_STATE_KEYS = (
    "result",
    "signature",
    "chat_history",
    "human_decision",
    "expediente_preliminar",
    "expediente_json",
    "artefactos_descarga",
    "analyzed_image",
    "analyzed_sample_name",
)


def _reset_analysis_session_state() -> None:
    """Elimina de session_state el expediente, artefactos y decisión humana previos."""
    for key in _ANALYSIS_STATE_KEYS:
        st.session_state.pop(key, None)


def workflow():
    if "workflow" not in st.session_state:
        st.session_state.workflow = graph()
    return st.session_state.workflow


def run(decision: bool | None = None) -> None:
    if decision is not None:
        st.session_state.human_decision = decision
        st.session_state.pop("expediente_preliminar", None)
        st.session_state.pop("expediente_json", None)
        st.session_state.pop("artefactos_descarga", None)
        payload = Command(resume=decision)
    else:
        if not model_ready:
            st.error("Modo Piloto deshabilitado: falta `models/validado.joblib`.")
            return
        _reset_analysis_session_state()
        st.session_state.analyzed_image = raw
        st.session_state.analyzed_sample_name = sample_name
        st.session_state.thread_config = {"configurable": {"thread_id": str(uuid4())}}
        payload = {
            "image": raw,
            "values": values,
            "demo": demo,
            "tramo": tramo.strip(),
            "question": question,
            "location": location,
        }
    with st.spinner("Procesando imagen, prioridad y fuentes…"):
        res = workflow().invoke(payload, st.session_state.thread_config)
        st.session_state.result = res
        st.session_state.signature = signature
        if res.get("estado_final") == "aprobado" and res.get("record"):
            st.session_state.expediente_preliminar = res["record"]
            st.session_state.expediente_json = json.dumps(res["record"], ensure_ascii=False, indent=2)
        else:
            st.session_state.pop("expediente_preliminar", None)
            st.session_state.pop("expediente_json", None)
            st.session_state.pop("artefactos_descarga", None)
        logger.info(
            "Flujo invocado desde Streamlit (decision=%s, estado_final=%s, tramo=%s)",
            decision,
            res.get("estado_final"),
            tramo,
        )


if not model_ready:
    st.info("Análisis bloqueado: el modo Piloto requiere `models/validado.joblib`.")

if st.button(
    "Analizar tramo",
    type="primary",
    disabled=not raw or not tramo.strip() or not district or not road or not question.strip() or not model_ready,
):
    run(None)

if st.session_state.get("signature") == signature and "result" in st.session_state:
    result = st.session_state.result
    estado_final = result.get("estado_final")

    render_status_banner(result)
    for error in result.get("errors", []):
        st.error(error)
    for warning in result.get("warnings", []):
        st.warning(warning)

    if estado_final == "entrada_invalida":
        with st.expander("Traza del agente (validación temprana)", expanded=True):
            render_timeline(result)
    else:
        render_discrepancy_alert(result)
        render_kpi_strip(result)

        tab_vis, tab_ml, tab_rag = st.tabs(
            [
                "Escenario 1 · Visión (YOLO11n)",
                "Escenario 2 · Prioridad y Factores (ML)",
                "Escenario 3 · Evidencia RAG y Traza LangGraph",
            ]
        )

        with tab_vis:
            vision = result.get("vision") or {}
            raw_for_vis = st.session_state.get("analyzed_image", raw)
            if not vision:
                st.info("No se ejecutó análisis visual para esta corrida.")
            elif vision.get("estado", "").startswith("no evaluable"):
                st.warning(vision["estado"])
            else:
                if raw_for_vis:
                    try:
                        st.image(
                            draw_boxes(raw_for_vis, vision.get("danos", [])),
                            caption=f"Estado: {vision['estado']} · Incertidumbre visual: {vision.get('incertidumbre_visual', 'media')}",
                            width="stretch",
                        )
                    except (OSError, ValueError):
                        st.warning("No fue posible dibujar las detecciones sobre la imagen.")
                    if st.button("Ver evidencia", key="btn_ver_evidencia"):
                        evidencia_vis = ui_components.preparar_evidencia_visual(
                            raw_for_vis,
                            vision,
                            sample_name=st.session_state.get("analyzed_sample_name", sample_name),
                        )
                        ui_components.mostrar_dialogo_evidencia(evidencia_vis)
                if vision.get("danos"):
                    st.dataframe(vision["danos"], hide_index=True)
                st.caption(
                    "Nota técnica: YOLO11n ubica deterioros superficiales en píxeles; "
                    "la profundidad física debe verificarse en campo."
                )

        with tab_ml:
            prio = result.get("priority") or {}
            if prio:
                st.markdown(
                    f"**Prioridad calculada:** `{prio['clase'].capitalize()}` (**{prio['puntaje']}/100**) · "
                    f"Origen: `{prio.get('origen', 'N/D')}`"
                )
                prio_vars = prio.get("variables") or {}
                if prio_vars.get("tipo_via") and prio_vars.get("trafico_diario") is not None:
                    _warn_if_extrapolation(
                        prio_vars["tipo_via"],
                        prio_vars["trafico_diario"],
                        prio.get("origen") == "entrenamiento sintético",
                    )
                render_priority_details(prio)
                st.json(prio_vars, expanded=False)
            else:
                st.info("No se calculó prioridad tabular para esta corrida.")

        with tab_rag:
            render_evidence_and_trace(result)

        render_approval_and_download(
            result,
            on_approve=lambda: run(True),
            on_reject=lambda: run(False),
        )
        if "response" in result:
            render_chat_panel(result, location)
