"""Pruebas automatizadas de la interfaz Streamlit con AppTest y unitarios UI."""
import copy
import json
import re

from PIL import Image
from streamlit.testing.v1 import AppTest

from src.config import ROOT
from src.schemas import ExpedientePreliminar
from src.ui import components as ui_components
from src.ui import expediente_a_markdown, preparar_evidencia_visual
from src.vision.detector import detectar_danos


def _extract_score(delta_text: str) -> float:
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)/100", delta_text or "")
    assert m, f"No se encontró puntaje en {delta_text!r}"
    return float(m.group(1))


def test_demo_streamlit(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    assert not app.exception

    score_default = _extract_score(app.metric[0].delta)
    app.slider[0].set_value(500).run()
    score_low = _extract_score(app.metric[0].delta)
    assert score_low < score_default
    assert any("extrapolación" in w.value.lower() for w in app.warning)

    app.slider[0].set_value(9800).run()
    score_high = _extract_score(app.metric[0].delta)
    assert score_high > score_default
    assert any("extrapolación" in w.value.lower() for w in app.warning)

    # Restaurar tráfico dentro del rango de colectora para analizar flujo completo
    app.slider[0].set_value(6500).run()

    q_input = next(w for w in app.text_input if w.label == "Pregunta sobre la inspección")
    q_input.set_value("¿Cuándo aplica el parchado superficial en pavimento flexible?").run()

    analyze_btn = next(b for b in app.button if b.label == "Analizar tramo")
    analyze_btn.click().run()
    assert not app.exception
    assert any("MTC-410" in x.value for x in app.markdown)
    assert any("Puntaje de prioridad (regla, 0–100)" in x.value for x in app.markdown)
    assert any("Probabilidad del modelo (sintético, no calibrada)" in x.value for x in app.markdown)
    assert any("Incertidumbre" in x.value for x in app.markdown)
    assert not app.get("download_button")

    # Abrir diálogo «Ver evidencia» antes de aprobar sin perder tramo ni resultado
    ev_btn = next(b for b in app.button if b.label == "Ver evidencia")
    ev_btn.click().run()
    assert not app.exception
    assert any("Umbral aplicado" in m.value for m in app.markdown)
    assert any("TP = `2`" in m.value for m in app.markdown)
    assert app.session_state["result"]["priority"]["puntaje"] > 0

    # Probar chat multi-turno con pregunta oficial de prioridad
    if app.chat_input:
        app.chat_input[0].set_value("¿En qué sección se sustenta la prioridad?").run()
        assert not app.exception
        assert any("MTC-PRI" in x.value for x in app.markdown)

    approve_btn = next(b for b in app.button if "Aprobar" in b.label)
    approve_btn.click().run()
    assert not app.exception
    downloads = app.get("download_button")
    assert len(downloads) == 2
    labels = [d.label for d in downloads]
    assert "Descargar expediente (.json)" in labels
    assert "Ficha legible (.md)" in labels
    exported = app.session_state["result"]["record"]
    assert exported["tramo"] == "PILOTO-01"
    assert exported["ubicacion"]["provincia"] == "Trujillo"
    assert "informe_preliminar" in exported and exported["informe_preliminar"]

    # Volver a abrir diálogo «Ver evidencia» tras aprobar y chatear -> conserva decisión, chat y expediente
    chat_len_before = len(app.session_state["chat_history"])
    next(b for b in app.button if b.label == "Ver evidencia").click().run()
    assert not app.exception
    assert app.session_state["human_decision"] is True
    assert app.session_state["expediente_preliminar"]["tramo"] == "PILOTO-01"
    assert len(app.session_state["chat_history"]) == chat_len_before


def test_piloto_deshabilitado_sin_modelo_validado(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert not (ROOT / "models" / "validado.joblib").exists()

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    assert not app.exception

    mode_radio = next(r for r in app.sidebar.radio if r.label == "Modo")
    mode_radio.set_value("Piloto con datos validados").run()
    assert not app.exception

    sidebar_warnings = [w.value for w in app.sidebar.warning]
    main_warnings = [w.value for w in app.warning]
    main_infos = [i.value for i in app.info]
    assert any("validado.joblib" in w and "deshabilitado" in w.lower() for w in sidebar_warnings)
    assert any("validado.joblib" in m for m in main_warnings + main_infos)

    analyze_btn = next(b for b in app.button if b.label == "Analizar tramo")
    assert analyze_btn.disabled is True
    assert not app.get("download_button")


def test_rechazo_humano_streamlit(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    assert not app.exception

    next(b for b in app.button if b.label == "Analizar tramo").click().run()
    assert not app.exception

    next(b for b in app.button if "Rechazar" in b.label).click().run()
    assert not app.exception
    assert app.session_state["result"]["estado_final"] == "rechazado_humano"
    assert "record" not in app.session_state["result"]
    assert "expediente_preliminar" not in app.session_state
    assert not app.get("download_button")
    assert any("rechazado_humano" in e.value for e in app.error)


def test_imagen_invalida_streamlit(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(ui_components, "cargar_muestra", lambda _nombre: b"archivo-corrupto-no-imagen")

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    assert not app.exception
    assert any("no se pudo previsualizar" in w.value.lower() for w in app.warning)

    analyze_btn = next(b for b in app.button if b.label == "Analizar tramo")
    assert analyze_btn.disabled is False
    analyze_btn.click().run()
    assert not app.exception

    assert app.session_state["result"]["estado_final"] == "entrada_invalida"
    assert "record" not in app.session_state["result"]
    assert "expediente_preliminar" not in app.session_state
    assert not app.get("download_button")
    assert any("entrada_invalida" in e.value for e in app.error)


def test_abstencion_incertidumbre_streamlit(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    assert not app.exception

    sample_box = next(s for s in app.selectbox if s.label == "Imagen de muestra")
    sample_box.set_value("fhwa-bache.jpg").run()

    next(b for b in app.button if b.label == "Analizar tramo").click().run()
    assert not app.exception

    assert app.session_state["result"]["estado_final"] == "abstencion_incertidumbre"
    assert "record" not in app.session_state["result"]
    assert "expediente_preliminar" not in app.session_state
    assert not app.get("download_button")
    assert not any("Aprobar" in b.label for b in app.button)
    assert any("abstencion_incertidumbre" in w.value for w in app.warning)
    assert any("verificación en campo" in w.value.lower() or "verificación presencial" in i.value.lower() for w in app.warning for i in app.info)


def test_segundo_caso_tras_aprobar_no_hereda_expediente_ni_descargas(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    assert not app.exception

    # Primer caso: aprobar
    next(b for b in app.button if b.label == "Analizar tramo").click().run()
    next(b for b in app.button if "Aprobar" in b.label).click().run()
    assert len(app.get("download_button")) == 2
    assert app.session_state["expediente_preliminar"]["estado_final"] == "aprobado"

    # Segundo caso: imagen inválida tras haber aprobado el primero
    monkeypatch.setattr(ui_components, "cargar_muestra", lambda _nombre: b"imagen-invalida-segundo-caso")
    next(b for b in app.button if b.label == "Analizar tramo").click().run()
    assert not app.exception
    assert app.session_state["result"]["estado_final"] == "entrada_invalida"
    assert not app.get("download_button")
    assert "expediente_preliminar" not in app.session_state
    assert "expediente_json" not in app.session_state


def test_expediente_a_markdown_unitario():
    base_data = json.loads((ROOT / "results" / "expediente_demo.json").read_text(encoding="utf-8"))
    exp_ok = ExpedientePreliminar.model_validate(base_data)
    md_ok = expediente_a_markdown(exp_ok)
    assert "PILOTO-01" in md_ok
    assert "60.4/100" in md_ok
    assert "2/3" in md_ok
    assert "FHWA-B8" in md_ok
    assert "MTC-410" in md_ok
    assert "aprobado" in md_ok

    data_alert = copy.deepcopy(base_data)
    data_alert["alerta_discrepancia"] = {
        "activa": True,
        "nivel": "alta",
        "severidad_inspeccionada": 0,
        "severidad_visual_estimada": 2,
        "reglas_activadas": ["diferencia_niveles"],
        "motivo": "Diferencia de 2 niveles entre severidad declarada y visual.",
    }
    data_alert["prioridad"]["variables"]["severidad_inspeccionada"] = 0
    exp_alert = ExpedientePreliminar.model_validate(data_alert)
    md_alert = expediente_a_markdown(exp_alert)
    assert "ACTIVA (ALTA)" in md_alert
    assert "0/3" in md_alert
    assert "2/3" in md_alert
    assert "Diferencia de 2 niveles" in md_alert


def test_preparar_evidencia_visual_con_y_sin_gt():
    # Con GT del manifest (tramo-ejemplo.jpg)
    demo_raw = (ROOT / "data_sample" / "tramo-ejemplo.jpg").read_bytes()
    vis_demo = detectar_danos(demo_raw)
    ev_demo = preparar_evidencia_visual(demo_raw, vis_demo, sample_name="tramo-ejemplo.jpg")
    assert isinstance(ev_demo["imagen"], Image.Image)
    assert ev_demo["es_demo"] is True
    assert ev_demo["umbral"] == 0.25
    assert ev_demo["conteo"] == {"tp": 2, "fp": 0, "fn": 0}
    assert "Rishabh-bgp" in ev_demo["fuente"]
    pixels_demo = set(ev_demo["imagen"].getdata())
    assert (34, 197, 94) in pixels_demo  # Verde GT (#22C55E)
    assert (249, 115, 22) in pixels_demo  # Naranja Pred (#F97316)

    # Con GT y fallo operativo (fhwa-bache.jpg)
    fhwa_raw = (ROOT / "data_sample" / "fhwa-bache.jpg").read_bytes()
    vis_fhwa = detectar_danos(fhwa_raw)
    ev_fhwa = preparar_evidencia_visual(fhwa_raw, vis_fhwa, sample_name="fhwa-bache.jpg")
    assert ev_fhwa["es_demo"] is True
    assert ev_fhwa["conteo"] == {"tp": 0, "fp": 1, "fn": 1}
    assert "FHWA-HRT-13-092" in ev_fhwa["fuente"]
    assert "compuesto" in ev_fhwa["explicacion"].lower()

    # Foto subida sin GT en manifest
    ev_user = preparar_evidencia_visual(demo_raw, vis_demo, sample_name=None)
    assert ev_user["es_demo"] is False
    assert ev_user["gt_boxes"] == []
    assert ev_user["conteo"] is None
    assert ev_user["fuente"] == "Foto subida por usuario"
    assert "solo evidencia disponible, sin gt" in ev_user["explicacion"].lower()
    pixels_user = set(ev_user["imagen"].getdata())
    assert (249, 115, 22) in pixels_user
    assert (34, 197, 94) not in pixels_user
