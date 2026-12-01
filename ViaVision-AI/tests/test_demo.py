"""Pruebas integradas del grafo LangGraph, control humano, discrepancia y trazas offline."""
import json
from uuid import uuid4

from langgraph.types import Command
from streamlit.testing.v1 import AppTest

import src.agents.flow as flow_mod
from src.agents.flow import (
    ESTADOS_FINALES,
    ejecutar_flujo_con_traza,
    evaluar_discrepancia,
    graph,
)
from src.config import ROOT
from src.schemas import ExpedientePreliminar
from scripts.evaluate_demo import VALUES, run_demo_suite


def _demo_location() -> dict:
    return {
        "departamento": "La Libertad",
        "provincia": "Trujillo",
        "distrito": "Trujillo",
        "via_o_sector": "Tramo simulado",
        "coordenadas": None,
        "origen": "simulado",
    }


def _demo_state(**overrides) -> dict:
    base = {
        "image": (ROOT / "data_sample" / "tramo-ejemplo.jpg").read_bytes(),
        "values": dict(VALUES),
        "demo": True,
        "tramo": "PILOTO-01",
        "question": "¿Qué profundidad se mide en un bache?",
        "location": _demo_location(),
    }
    base.update(overrides)
    return base


def test_piloto_local_sin_mutar_resultados():
    report = run_demo_suite(save_outputs=False)
    assert all(report["pruebas"].values())
    assert report["traza"] == [
        "verificar_metadatos",
        "calcular_prioridad",
        "detectar_danos",
        "recuperar_normativa",
        "evaluar_incertidumbre",
        "revision_humana",
        "registrar_inspeccion_preliminar",
    ]


def test_corte_temprano_entrada_invalida_no_ejecuta_inferencia(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    call_counts = {"prioridad": 0, "vision": 0, "rag": 0}

    def spy_prioridad(*_args, **_kwargs):
        call_counts["prioridad"] += 1
        return {}

    def spy_vision(*_args, **_kwargs):
        call_counts["vision"] += 1
        return {}

    def spy_rag(*_args, **_kwargs):
        call_counts["rag"] += 1
        return ("", "")

    monkeypatch.setattr(flow_mod, "calcular_prioridad", spy_prioridad)
    monkeypatch.setattr(flow_mod, "detectar_danos", spy_vision)
    monkeypatch.setattr(flow_mod, "answer", spy_rag)

    wf = graph()

    # Caso 1: imagen inválida
    res_img = ejecutar_flujo_con_traza(
        wf,
        _demo_state(image=b"imagen corrupta no valida"),
        {"configurable": {"thread_id": str(uuid4())}},
    )
    st_img = res_img["estado"]
    assert call_counts == {"prioridad": 0, "vision": 0, "rag": 0}
    assert res_img["nodos_ejecutados"] == ["verificar_metadatos"]
    assert st_img["trace"] == ["verificar_metadatos"]
    assert st_img["entrada_valida"] is False
    assert st_img["metadata_ok"] is False
    assert st_img["estado_final"] == "entrada_invalida"
    assert "record" not in st_img
    assert st_img["errors"] and st_img["mensaje_estado"]

    # Caso 2: metadatos inválidos (tramo vacío + piloto sin distrito)
    res_meta = ejecutar_flujo_con_traza(
        wf,
        _demo_state(tramo="   ", demo=False, location={"distrito": "", "via_o_sector": ""}),
        {"configurable": {"thread_id": str(uuid4())}},
    )
    st_meta = res_meta["estado"]
    assert call_counts == {"prioridad": 0, "vision": 0, "rag": 0}
    assert res_meta["nodos_ejecutados"] == ["verificar_metadatos"]
    assert st_meta["estado_final"] == "entrada_invalida"
    assert "record" not in st_meta


def test_estados_finales_abstencion_rechazo_y_aprobacion(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    wf = graph()

    # 1. Abstención por incertidumbre alta (imagen FHWA con confianza visual < 0.45)
    fhwa_bytes = (ROOT / "data_sample" / "fhwa-bache.jpg").read_bytes()
    abs_run = ejecutar_flujo_con_traza(
        wf,
        _demo_state(image=fhwa_bytes, tramo="PILOTO-ABS"),
        {"configurable": {"thread_id": str(uuid4())}},
    )
    abs_st = abs_run["estado"]
    assert abs_st["estado_final"] == "abstencion_incertidumbre"
    assert abs_st["estado_final"] in ESTADOS_FINALES
    assert abs_st["incertidumbre"]["nivel"] == "alta"
    assert "verificación en campo" in abs_st["mensaje_estado"].lower()
    assert "inspector" in abs_st["mensaje_estado"].lower()
    assert "record" not in abs_st
    assert abs_run["nodos_ejecutados"] == [
        "verificar_metadatos",
        "prioridad",
        "vision",
        "evidencia",
        "incertidumbre",
    ]

    # 2. Rechazo humano vía Command(resume=False)
    rej_cfg = {"configurable": {"thread_id": str(uuid4())}}
    preview = wf.invoke(_demo_state(tramo="PILOTO-REJ"), rej_cfg)
    assert preview.get("__interrupt__")
    assert "record" not in preview

    rejected = wf.invoke(Command(resume=False), rej_cfg)
    assert rejected["estado_final"] == "rechazado_humano"
    assert rejected["estado_final"] in ESTADOS_FINALES
    assert rejected["approved"] is False
    assert "record" not in rejected
    assert "registrar_inspeccion_preliminar" not in rejected["trace"]

    # 3. Aprobación vía Command(resume=True)
    app_run = ejecutar_flujo_con_traza(
        wf,
        _demo_state(tramo="PILOTO-APR"),
        {"configurable": {"thread_id": str(uuid4())}},
        resume_decision=True,
    )
    app_st = app_run["estado"]
    assert app_st["estado_final"] == "aprobado"
    assert app_st["approved"] is True
    assert app_st["record"]["estado_final"] == "aprobado"
    assert ExpedientePreliminar.model_validate(app_st["record"]).estado_final == "aprobado"


def test_evaluar_discrepancia_condiciones_y_preservacion_severidad(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    # Condición 1: diferencia >= 2 niveles (0 declarada vs 2 visual por Bache confiable)
    alerta_diff = evaluar_discrepancia(
        0,
        [
            {"clase": "Bache", "caja": [10, 10, 80, 80], "confianza": 0.62},
            {"clase": "Bache", "caja": [100, 30, 150, 70], "confianza": 0.48},
        ],
    )
    assert alerta_diff["activa"] is True
    assert alerta_diff["nivel"] == "alta"
    assert alerta_diff["severidad_inspeccionada"] == 0
    assert alerta_diff["severidad_visual_estimada"] == 2
    assert "diferencia_niveles" in alerta_diff["reglas_activadas"]

    # Condición 2: severidad alta (3/3) y 0 detecciones
    alerta_alta_sin_det = evaluar_discrepancia(3, [])
    assert alerta_alta_sin_det["activa"] is True
    assert alerta_alta_sin_det["nivel"] == "alta"
    assert alerta_alta_sin_det["severidad_visual_estimada"] == 0
    assert "severidad_alta_sin_detecciones" in alerta_alta_sin_det["reglas_activadas"]

    # Condición 3: severidad baja (1/3) con Bache conf >= 0.50 (aun cuando |1 - 2| == 1 < 2)
    alerta_baja_bache = evaluar_discrepancia(
        1,
        [{"clase": "Bache", "caja": [15, 15, 90, 90], "confianza": 0.55}],
    )
    assert alerta_baja_bache["activa"] is True
    assert alerta_baja_bache["nivel"] == "moderada"
    assert alerta_baja_bache["severidad_inspeccionada"] == 1
    assert alerta_baja_bache["severidad_visual_estimada"] == 2
    assert "severidad_baja_con_bache_confiable" in alerta_baja_bache["reglas_activadas"]

    # Casos sin activación (consistencia o diferencia < 2 sin Bache >= 0.5)
    cons_ok = evaluar_discrepancia(
        2,
        [{"clase": "Bache", "caja": [10, 10, 80, 80], "confianza": 0.62}],
    )
    assert cons_ok["activa"] is False
    assert cons_ok["nivel"] == "ninguna"

    cons_grieta = evaluar_discrepancia(
        0,
        [{"clase": "Grieta", "caja": [10, 10, 80, 80], "confianza": 0.65}],
    )
    assert cons_grieta["activa"] is False
    assert cons_grieta["severidad_visual_estimada"] == 1

    cons_bache_bajo = evaluar_discrepancia(
        1,
        [{"clase": "Bache", "caja": [10, 10, 80, 80], "confianza": 0.40}],
    )
    assert cons_bache_bajo["activa"] is False

    # Flujo completo: preserva severidad_inspeccionada sin sobrescribirla
    wf = graph()
    disc_vals = dict(
        trafico_diario=500,
        antiguedad_anios=4,
        reparaciones_24m=0,
        tipo_via="local",
        precipitacion_mm_30d=10,
        severidad_inspeccionada=0,
    )
    disc_run = ejecutar_flujo_con_traza(
        wf,
        _demo_state(values=disc_vals, tramo="PILOTO-DISC"),
        {"configurable": {"thread_id": str(uuid4())}},
        resume_decision=True,
    )
    rec = disc_run["estado"]["record"]
    assert rec["prioridad"]["variables"]["severidad_inspeccionada"] == 0
    assert rec["alerta_discrepancia"]["activa"] is True
    assert rec["alerta_discrepancia"]["severidad_inspeccionada"] == 0
    assert rec["alerta_discrepancia"]["severidad_visual_estimada"] == 2


def test_compatibilidad_expediente_demo_y_trazas_flujo():
    demo_record = json.loads((ROOT / "results" / "expediente_demo.json").read_text(encoding="utf-8"))
    validated = ExpedientePreliminar.model_validate(demo_record)
    assert validated.estado_final == "aprobado"
    assert isinstance(validated.alerta_discrepancia, dict)
    assert validated.alerta_discrepancia["activa"] is False
    assert validated.alerta_discrepancia["severidad_inspeccionada"] == 2
    assert validated.alerta_discrepancia["severidad_visual_estimada"] == 2

    # Compatibilidad hacia atrás con expedientes previos sin campos nuevos
    legacy_record = {
        k: v for k, v in demo_record.items() if k not in {"estado_final", "alerta_discrepancia"}
    }
    legacy_validated = ExpedientePreliminar.model_validate(legacy_record)
    assert legacy_validated.estado_final == "aprobado"
    assert legacy_validated.alerta_discrepancia is None

    trazas = json.loads((ROOT / "results" / "trazas_flujo.json").read_text(encoding="utf-8"))
    esc = trazas["escenarios"]
    assert set(esc.keys()) == {"aprobado", "invalido", "abstencion", "rechazado", "discrepancia"}
    assert esc["aprobado"]["salida"]["estado_final"] == "aprobado"
    assert esc["invalido"]["salida"]["estado_final"] == "entrada_invalida"
    assert esc["invalido"]["nodos_ejecutados"] == ["verificar_metadatos"]
    assert esc["abstencion"]["salida"]["estado_final"] == "abstencion_incertidumbre"
    assert esc["rechazado"]["salida"]["estado_final"] == "rechazado_humano"
    assert esc["rechazado"]["salida"]["tiene_expediente"] is False
    assert esc["discrepancia"]["salida"]["alerta_discrepancia"]["activa"] is True
    assert esc["discrepancia"]["salida"]["severidad_inspeccionada"] == 0
    assert esc["discrepancia"]["salida"]["severidad_visual_estimada"] == 2


def test_streamlit_rechazo_discrepancia_y_limpieza_sesion(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    assert not app.exception

    # Cambiar severidad inspeccionada a 0 · ninguna para disparar alerta de discrepancia con tramo-ejemplo.jpg
    sev_box = next(s for s in app.selectbox if s.label == "Severidad declarada por inspección")
    sev_box.set_value(0).run()

    next(b for b in app.button if b.label == "Analizar tramo").click().run()
    assert not app.exception
    assert any("discrepancia" in w.value.lower() for w in app.warning)

    # Aprobar primer caso -> debe generar expediente y botones de descarga (.json + .md)
    next(b for b in app.button if "Aprobar" in b.label).click().run()
    assert not app.exception
    downloads = app.get("download_button")
    assert len(downloads) == 2
    labels = [d.label for d in downloads]
    assert any(".json" in lbl for lbl in labels) and any(".md" in lbl for lbl in labels)
    assert app.session_state["expediente_preliminar"]["estado_final"] == "aprobado"

    # Iniciar nuevo análisis: debe limpiar expediente previo y descarga antes de decidir
    next(b for b in app.button if b.label == "Analizar tramo").click().run()
    assert not app.exception
    assert not app.get("download_button")
    assert "expediente_preliminar" not in app.session_state
    assert "human_decision" not in app.session_state

    # Rechazar revisión humana -> estado rechazado_humano, sin descarga ni expediente guardado
    next(b for b in app.button if "Rechazar" in b.label).click().run()
    assert not app.exception
    assert not app.get("download_button")
    assert "expediente_preliminar" not in app.session_state
    assert app.session_state["result"]["estado_final"] == "rechazado_humano"
    assert "record" not in app.session_state["result"]
    assert any("rechazado_humano" in e.value for e in app.error)
