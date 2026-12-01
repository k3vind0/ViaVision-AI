"""Grabación automatizada del demo interactivo de VíaVision AI en Streamlit y exportación a MP4.

Recorre la interfaz real en ``http://localhost:8501`` (100 % offline, modo Demostración):
- Tramo A (``fhwa-bache.jpg``): detección con incertidumbre alta, diálogo «Ver evidencia» y abstención.
- Tramo B (``tramo-ejemplo.jpg``): tráfico 9800 veh/día en colectora (extrapolación), pestañas
  Escenario 2 y Escenario 3, consulta normativa en el chatbot, aprobación humana y descarga dual.

Intenta capturar video ``.webm`` si el binario ffmpeg de Playwright está disponible; en caso
contrario (o en paralelo) guarda una secuencia de fotogramas PNG reales a 1920x1080 y los
ensambla en ``.mp4`` mediante PowerPoint COM (``Presentation.CreateVideo``) sin depender de
``ffmpeg`` externo.
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_MP4 = ROOT / "docs" / "Video_demo_ViaVision_AI.mp4"
URL = os.getenv("VIAVISION_URL", "http://localhost:8501")

BROWSER_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
]


@dataclass
class FrameRecord:
    """Metadato de un fotograma real capturado durante el recorrido Playwright."""

    index: int
    filename: str
    duration_s: float
    section: str
    caption: str


def _pick_browser() -> str | None:
    for path in BROWSER_CANDIDATES:
        if os.path.isfile(path):
            return path
    return None


def _is_server_ready(url: str) -> bool:
    health_url = url.rstrip("/") + "/_stcore/health"
    try:
        with urllib.request.urlopen(health_url, timeout=2) as resp:
            return resp.status == 200
    except (urllib.error.URLError, TimeoutError, ValueError):
        return False


def _start_streamlit_server(url: str) -> subprocess.Popen | None:
    """Inicia Streamlit headless en modo 100 % offline si no hay servidor activo en ``url``."""
    if _is_server_ready(url):
        return None

    env = os.environ.copy()
    env.pop("OPENAI_API_KEY", None)
    env["OPENAI_API_KEY"] = ""
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(ROOT / "app.py"),
        "--server.headless",
        "true",
        "--server.port",
        "8501",
        "--browser.gatherUsageStats",
        "false",
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.time() + 45.0
    while time.time() < deadline:
        if _is_server_ready(url):
            return proc
        if proc.poll() is not None:
            raise RuntimeError(f"Streamlit terminó prematuramente con código {proc.returncode}.")
        time.sleep(0.5)
    proc.terminate()
    raise TimeoutError("Streamlit no respondió en /_stcore/health tras 45 s.")


def _wait_idle(page, extra_ms: int = 600) -> None:
    page.wait_for_selector("text=Prioridad estimada", timeout=30000)
    page.wait_for_selector("button:has-text('Analizar tramo')", timeout=30000)
    page.wait_for_function(
        "() => !document.querySelector('[data-testid=\"stStatusWidget\"] button')",
        timeout=30000,
    )
    if extra_ms > 0:
        page.wait_for_timeout(extra_ms)


def _scroll_to_element(page, locator, offset_px: int = 72) -> None:
    locator.evaluate(
        """(el, offsetPx) => {
            if (document.activeElement && typeof document.activeElement.blur === 'function') {
                document.activeElement.blur();
            }
            const findScroller = (node) => {
                let cur = node ? node.parentElement : null;
                while (cur && cur !== document.body && cur !== document.documentElement) {
                    const style = getComputedStyle(cur);
                    if ((style.overflowY === 'auto' || style.overflowY === 'scroll') && cur.scrollHeight > cur.clientHeight + 2) {
                        return cur;
                    }
                    cur = cur.parentElement;
                }
                for (const sel of ['section[data-testid="stMain"]', 'section[data-testid="stAppScrollToBottomContainer"]']) {
                    const cand = document.querySelector(sel);
                    if (cand && cand.scrollHeight > cand.clientHeight + 2) return cand;
                }
                return null;
            };
            const header = document.querySelector('header[data-testid="stHeader"]');
            const headerBottom = header ? header.getBoundingClientRect().bottom : 0;
            const targetTop = Math.max(offsetPx, headerBottom + 18);
            const scroller = findScroller(el);
            const delta = el.getBoundingClientRect().top - targetTop;
            if (scroller) {
                scroller.scrollTop = Math.max(0, scroller.scrollTop + delta);
                scroller.dispatchEvent(new Event('scroll', { bubbles: true }));
            } else {
                window.scrollBy({ top: delta, behavior: 'instant' });
            }
        }""",
        offset_px,
    )


def _scroll_selector(page, selector: str, offset_px: int = 72) -> None:
    loc = page.locator(selector).first
    if loc.count():
        _scroll_to_element(page, loc, offset_px=offset_px)


def _scroll_by(page, delta_y: int) -> None:
    page.evaluate(
        """(dy) => {
            const findMainScroller = () => {
                for (const sel of ['section[data-testid="stMain"]', 'section[data-testid="stAppScrollToBottomContainer"]']) {
                    const cand = document.querySelector(sel);
                    if (cand && cand.scrollHeight > cand.clientHeight + 2) return cand;
                }
                return null;
            };
            const scroller = findMainScroller();
            if (scroller) {
                scroller.scrollTop = Math.max(0, scroller.scrollTop + dy);
                scroller.dispatchEvent(new Event('scroll', { bubbles: true }));
            } else {
                window.scrollBy({ top: dy, behavior: 'instant' });
            }
        }""",
        delta_y,
    )


class DemoRecorder:
    """Captura secuencial de fotogramas reales PNG durante el recorrido en Playwright."""

    def __init__(self, page, frames_dir: Path) -> None:
        self.page = page
        self.frames_dir = frames_dir
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.records: list[FrameRecord] = []

    def snap(self, section: str, caption: str, duration_s: float = 1.2) -> Path:
        idx = len(self.records) + 1
        filename = f"frame_{idx:04d}.png"
        path = self.frames_dir / filename
        self.page.screenshot(path=str(path))
        self.records.append(
            FrameRecord(
                index=idx,
                filename=filename,
                duration_s=round(float(duration_s), 2),
                section=section,
                caption=caption,
            )
        )
        return path

    def wait_with_ticks(
        self,
        total_ms: int,
        interval_ms: int = 700,
        section: str = "",
        caption: str = "",
    ) -> None:
        remaining = total_ms
        while remaining > 0:
            step = min(interval_ms, remaining)
            self.page.wait_for_timeout(step)
            self.snap(section, caption, duration_s=max(0.6, step / 1000.0))
            remaining -= step

    def smooth_scroll_by(
        self,
        total_dy: int,
        steps: int = 3,
        step_ms: int = 350,
        section: str = "",
        caption: str = "",
    ) -> None:
        chunk = total_dy / max(1, steps)
        for _ in range(steps):
            _scroll_by(self.page, int(round(chunk)))
            self.page.wait_for_timeout(step_ms)
            self.snap(section, caption, duration_s=0.7)

    def save_manifest(self) -> Path:
        manifest_path = self.frames_dir / "manifest.json"
        total_duration = round(sum(r.duration_s for r in self.records), 2)
        payload = {
            "total_frames": len(self.records),
            "estimated_duration_s": total_duration,
            "frames": [asdict(r) for r in self.records],
        }
        manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return manifest_path


def _select_sample(page, rec: DemoRecorder, sample_name: str, section: str) -> None:
    box = (
        page.locator('[data-testid="stSelectbox"]')
        .filter(has_text="Imagen de muestra")
        .locator('[data-baseweb="select"]')
        .first
    )
    _scroll_to_element(page, box, offset_px=100)
    page.wait_for_timeout(300)
    box.click()
    page.wait_for_timeout(350)
    rec.snap(section, f"Selector de imagen de muestra ({sample_name})", duration_s=0.8)
    page.get_by_role("option", name=sample_name).first.click()
    _wait_idle(page, 600)
    rec.snap(section, f"Muestra seleccionada: {sample_name}", duration_s=1.5)


def _set_traffic_steps(
    page,
    rec: DemoRecorder,
    target_value: int,
    section: str,
) -> None:
    slider = (
        page.locator('[data-testid="stSlider"]')
        .filter(has_text="Tráfico diario")
        .locator('[role="slider"]')
        .first
    )
    _scroll_to_element(page, slider, offset_px=120)
    slider.focus()
    cur_val = int(float(slider.get_attribute("aria-valuenow") or "6500"))
    step = 100
    diff = target_value - cur_val
    key = "ArrowRight" if diff >= 0 else "ArrowLeft"
    total_presses = abs(diff) // step
    batch_size = 11
    done = 0
    while done < total_presses:
        n = min(batch_size, total_presses - done)
        for _ in range(n):
            slider.press(key)
        done += n
        _wait_idle(page, 350)
        now_val = int(float(slider.get_attribute("aria-valuenow") or str(target_value)))
        dur = 1.8 if done >= total_presses else 0.7
        rec.snap(section, f"Tráfico diario ajustado a {now_val} veh/día (vía colectora)", duration_s=dur)


def _wait_for_selector_with_snaps(
    page,
    rec: DemoRecorder,
    selector: str,
    timeout_s: float,
    section: str,
    caption: str,
) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if page.locator(selector).count() > 0:
            _wait_idle(page, 500)
            return
        page.wait_for_timeout(700)
        rec.snap(section, caption, duration_s=0.7)
    raise TimeoutError(f"Tiempo agotado esperando '{selector}'.")


def _run_walkthrough(page, frames_dir: Path) -> Path:
    rec = DemoRecorder(page, frames_dir)

    # 0. Apertura e interfaz inicial
    page.goto(URL, wait_until="domcontentloaded")
    _wait_idle(page, 1200)
    _scroll_selector(page, ".vv-hero", offset_px=64)
    rec.snap("Introducción", "Interfaz VíaVision AI · Grupo 11 (UNT) · Modo Demostración offline", duration_s=2.4)
    rec.smooth_scroll_by(360, steps=2, step_ms=350, section="Introducción", caption="Formulario de inspección y prioridad preliminar (Media · 60.4/100)")
    rec.snap("Introducción", "Vista inicial completa antes del análisis", duration_s=1.4)

    # 1. Tramo A — Caso FHWA (abstención + evidencia)
    _scroll_selector(page, ".vv-hero", offset_px=64)
    _select_sample(page, rec, "fhwa-bache.jpg", section="Tramo A · Caso FHWA")

    analyze_btn = page.get_by_role("button", name="Analizar tramo")
    _scroll_to_element(page, analyze_btn, offset_px=380)
    rec.snap("Tramo A · Caso FHWA", "Listo para analizar fhwa-bache.jpg (fuente FHWA-HRT-13-092)", duration_s=1.0)
    analyze_btn.click()
    _wait_for_selector_with_snaps(
        page,
        rec,
        "text=abstencion_incertidumbre",
        45.0,
        section="Tramo A · Caso FHWA",
        caption="Ejecutando pipeline LangGraph sobre fhwa-bache.jpg",
    )

    _scroll_selector(page, '[data-testid="stAlert"]:has-text("abstencion_incertidumbre")', offset_px=72)
    rec.snap("Tramo A · Caso FHWA", "Banner abstencion_incertidumbre y KPIs (incertidumbre visual alta)", duration_s=2.6)

    ev_btn = page.get_by_role("button", name="Ver evidencia")
    _scroll_to_element(page, ev_btn, offset_px=740)
    rec.snap("Tramo A · Caso FHWA", "Escenario 1 · Visión (YOLO11n) y acceso a Ver evidencia", duration_s=2.0)
    ev_btn.click()
    page.wait_for_selector("text=Evidencia visual del tramo", timeout=15000)
    page.wait_for_timeout(500)
    rec.snap(
        "Tramo A · Ver evidencia",
        "Diálogo Ver evidencia: GT Bache (verde) vs Pred Grieta 29% (naranja) · TP=0, FP=1, FN=1",
        duration_s=3.4,
    )
    dialog = page.locator('[role="dialog"]').first
    if dialog.count():
        dialog.evaluate("el => { el.scrollTop = el.scrollHeight; }")
        page.wait_for_timeout(400)
        rec.snap(
            "Tramo A · Ver evidencia",
            "Detalle operativo: Bache localizado (IoU=0.8492) con confianza 0.1635 < 0.25",
            duration_s=2.4,
        )

    close_btn = page.locator('[role="dialog"] button[aria-label="Close"]').first
    if close_btn.count():
        close_btn.click()
    else:
        page.keyboard.press("Escape")
    _wait_idle(page, 400)

    _scroll_selector(page, '[data-testid="stAlert"]:has-text("abstencion_incertidumbre")', offset_px=72)
    rec.snap("Tramo A · Caso FHWA", "Estado final abstencion_incertidumbre tras cerrar diálogo", duration_s=1.6)
    _scroll_selector(page, "text=La exportación está deshabilitada", offset_px=420)
    if page.locator('[data-testid="stDownloadButton"]').count() != 0:
        raise AssertionError("Tramo A (abstencion_incertidumbre) no debe mostrar botones de descarga.")
    rec.snap(
        "Tramo A · Caso FHWA",
        "Exportación deshabilitada (0 botones de descarga; requiere verificación en campo)",
        duration_s=2.4,
    )

    # 2. Tramo B — Caso tramo-ejemplo.jpg (extrapolación, Escenario 2, Escenario 3, RAG, aprobación y descarga dual)
    _select_sample(page, rec, "tramo-ejemplo.jpg", section="Tramo B · tramo-ejemplo.jpg")
    _set_traffic_steps(page, rec, 9800, section="Tramo B · Extrapolación ML")

    _scroll_selector(page, '[data-testid="stAlert"]:has-text("Extrapolación de tráfico detectada")', offset_px=280)
    rec.snap(
        "Tramo B · Extrapolación ML",
        "Alerta de extrapolación a 9800 veh/día en colectora (fuera de [2373, 7797]) · Alta 99.1/100",
        duration_s=2.6,
    )

    q_box = page.get_by_label("Pregunta sobre la inspección")
    _scroll_to_element(page, q_box, offset_px=260)
    q_box.fill("¿Cuándo aplica el parchado superficial en pavimento flexible?")
    q_box.press("Enter")
    _wait_idle(page, 500)
    rec.snap("Tramo B · Análisis integrado", "Consulta normativa cargada; ejecutando tramo-ejemplo.jpg", duration_s=1.0)

    page.get_by_role("button", name="Analizar tramo").click()
    _wait_for_selector_with_snaps(
        page,
        rec,
        "text=Control Humano Obligatorio",
        45.0,
        section="Tramo B · Análisis integrado",
        caption="Ejecutando visión, prioridad ML, RAG y grafo LangGraph",
    )

    _scroll_selector(page, ".vv-kpi-grid", offset_px=80)
    rec.snap(
        "Tramo B · KPIs y Visión",
        "KPIs actualizados (Alta 99.1/100 · 2 detecciones YOLO11n · 3 fuentes RAG)",
        duration_s=2.2,
    )

    # Pestaña Escenario 2 · Prioridad y Factores (ML)
    tab_ml = page.get_by_role("tab", name="Escenario 2 · Prioridad y Factores (ML)")
    _scroll_to_element(page, tab_ml, offset_px=90)
    tab_ml.click()
    _wait_idle(page, 500)
    _scroll_selector(page, ".vv-kpi-grid", offset_px=75)
    rec.snap(
        "Tramo B · Escenario 2 (ML)",
        "Escenario 2: puntaje por regla, aviso de extrapolación y probabilidades sintéticas",
        duration_s=2.4,
    )
    _scroll_selector(page, ".vv-chips", offset_px=340)
    rec.snap(
        "Tramo B · Escenario 2 (ML)",
        "Incertidumbre ML (Margen y Entropía) y factores explicativos",
        duration_s=2.2,
    )

    # Pestaña Escenario 3 · Evidencia RAG y Traza LangGraph
    tab_rag = page.get_by_role("tab", name="Escenario 3 · Evidencia RAG y Traza LangGraph")
    _scroll_to_element(page, tab_rag, offset_px=90)
    tab_rag.click()
    _wait_idle(page, 500)
    mtc_exp = page.locator("summary", has_text="MTC-410").first
    if mtc_exp.count():
        mtc_exp.click()
        page.wait_for_timeout(400)
    _scroll_selector(page, "text=Respuesta fundamentada del sistema", offset_px=80)
    rec.snap(
        "Tramo B · Escenario 3 (RAG)",
        "Escenario 3: respuesta fundamentada con citas [MTC-410] y fuente desplegada",
        duration_s=2.6,
    )
    _scroll_selector(page, ".vv-timeline", offset_px=140)
    rec.snap(
        "Tramo B · Escenario 3 (Traza)",
        "Traza de ejecución LangGraph con latencias por nodo",
        duration_s=2.2,
    )

    # Chatbot multi-turno con cita normativa MTC
    chat_input = page.locator('[data-testid="stChatInputTextArea"], [data-testid="stChatInput"] textarea').first
    _scroll_to_element(page, chat_input, offset_px=520)
    chat_input.click()
    chat_input.fill("¿Qué dice el MTC sobre el parchado de baches?")
    page.wait_for_timeout(350)
    rec.snap(
        "Tramo B · Chatbot normativo",
        "Pregunta en el asistente multi-turno sobre normativa MTC para baches",
        duration_s=1.2,
    )
    chat_input.press("Enter")
    page.wait_for_function(
        "() => document.querySelectorAll('[data-testid=\"stChatMessage\"]').length >= 3",
        timeout=30000,
    )
    _wait_idle(page, 600)
    last_msg = page.locator('[data-testid="stChatMessage"]').last
    _scroll_to_element(page, last_msg, offset_px=260)
    rec.snap(
        "Tramo B · Chatbot normativo",
        "Respuesta verificable del chatbot citando [MTC-410], [MTC-415] y [FHWA-B8]",
        duration_s=3.0,
    )

    # Aprobación humana HITL y descarga dual
    approve_btn = page.get_by_role("button", name="Aprobar y preparar expediente preliminar")
    _scroll_to_element(page, approve_btn, offset_px=520)
    rec.snap(
        "Tramo B · Control Humano (HITL)",
        "Panel Control Humano Obligatorio (LangGraph interrupt) previo a aprobar",
        duration_s=1.8,
    )
    approve_btn.click()
    _wait_for_selector_with_snaps(
        page,
        rec,
        "text=Revisión aprobada",
        30.0,
        section="Tramo B · Aprobación y Descarga Dual",
        caption="Reanudando grafo LangGraph tras aprobación humana",
    )

    page.wait_for_selector("button:has-text('Descargar expediente (.json)')", timeout=15000)
    page.wait_for_selector("button:has-text('Ficha legible (.md)')", timeout=15000)
    _scroll_selector(page, ".vv-review-approved", offset_px=260)
    rec.snap(
        "Tramo B · Aprobación y Descarga Dual",
        "Expediente aprobado (Pydantic) con descarga dual: expediente (.json) y ficha (.md)",
        duration_s=3.5,
    )
    _scroll_selector(page, '[data-testid="stAlert"]:has-text("Estado del flujo: aprobado")', offset_px=80)
    rec.snap(
        "Cierre · Flujo verificado",
        "Banner estado_final: aprobado · Sistema 100 % offline verificado",
        duration_s=2.4,
    )

    return rec.save_manifest()


def record_frames(
    frames_dir: Path,
    url: str = URL,
    try_webm: bool = False,
    webm_dir: Path | None = None,
    auto_server: bool = True,
) -> tuple[Path, Path | None]:
    """Ejecuta el recorrido vivo en Streamlit y devuelve ``(manifest_path, webm_path)``."""
    server_proc = _start_streamlit_server(url) if auto_server else None
    exe = _pick_browser()
    webm_path: Path | None = None

    try:
        with sync_playwright() as p:
            launch_kwargs: dict = {"headless": True}
            if exe:
                launch_kwargs["executable_path"] = exe
            browser = p.chromium.launch(**launch_kwargs)
            ctx_kwargs: dict = {
                "viewport": {"width": 1600, "height": 900},
                "device_scale_factor": 1.2,
            }

            if try_webm and webm_dir is not None:
                webm_dir.mkdir(parents=True, exist_ok=True)
                try:
                    test_ctx = browser.new_context(
                        **ctx_kwargs,
                        record_video_dir=str(webm_dir),
                        record_video_size={"width": 1280, "height": 720},
                    )
                    test_page = test_ctx.new_page()
                    test_page.close()
                    test_ctx.close()
                    ctx_kwargs["record_video_dir"] = str(webm_dir)
                    ctx_kwargs["record_video_size"] = {"width": 1280, "height": 720}
                except Exception as exc:
                    print(f"Aviso: grabación .webm de Playwright no disponible ({exc}). Se usarán fotogramas PNG.")

            context = browser.new_context(**ctx_kwargs)
            page = context.new_page()
            manifest_path = _run_walkthrough(page, frames_dir)
            video_obj = page.video if "record_video_dir" in ctx_kwargs else None
            context.close()
            if video_obj is not None:
                try:
                    webm_path = Path(video_obj.path())
                except Exception:
                    webm_path = None
            browser.close()
            return manifest_path, webm_path
    finally:
        if server_proc is not None and server_proc.poll() is None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                server_proc.kill()


def _export_mp4_via_win32com(manifest_path: Path, output_mp4: Path, resolution: int = 1080) -> None:
    import win32com.client  # type: ignore

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frames = manifest["frames"]
    frames_dir = manifest_path.parent
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    if output_mp4.exists():
        output_mp4.unlink()

    app = win32com.client.Dispatch("PowerPoint.Application")
    prs = None
    try:
        prs = app.Presentations.Add(WithWindow=False)
        prs.PageSetup.SlideWidth = 960.0
        prs.PageSetup.SlideHeight = 540.0
        for idx, frame in enumerate(frames, 1):
            slide = prs.Slides.Add(idx, 12)
            img_path = str((frames_dir / frame["filename"]).resolve())
            slide.Shapes.AddPicture(img_path, False, True, 0, 0, 960.0, 540.0)
            caption = str(frame.get("caption") or "").strip()
            if caption:
                pill = slide.Shapes.AddShape(5, 190.0, 4.0, 640.0, 20.0)  # msoShapeRoundedRectangle = 5
                pill.Fill.Solid()
                pill.Fill.ForeColor.RGB = 0x331D0F  # BGR para #0F1D33
                pill.Line.Visible = 0
                tf = pill.TextFrame2
                tf.WordWrap = 0
                tf.MarginLeft = 10.0
                tf.MarginRight = 10.0
                tf.MarginTop = 2.0
                tf.MarginBottom = 2.0
                tf.TextRange.Text = caption
                tf.TextRange.Font.Name = "Segoe UI"
                tf.TextRange.Font.Size = 9.5
                tf.TextRange.Font.Bold = -1
                tf.TextRange.Font.Fill.ForeColor.RGB = 0xFFFFFF
            slide.SlideShowTransition.AdvanceOnTime = True
            slide.SlideShowTransition.AdvanceTime = float(frame["duration_s"])

        prs.CreateVideo(str(output_mp4.resolve()), True, 2, resolution, 30, 85)
        deadline = time.time() + 300.0
        while prs.CreateVideoStatus in (1, 2):
            if time.time() > deadline:
                raise TimeoutError("PowerPoint CreateVideo superó el tiempo límite (300 s).")
            time.sleep(0.5)
        if prs.CreateVideoStatus != 3 or not output_mp4.is_file():
            raise RuntimeError(f"PowerPoint CreateVideo falló (status={prs.CreateVideoStatus}).")
    finally:
        if prs is not None:
            prs.Close()
        app.Quit()


def _export_mp4_via_powershell_com(manifest_path: Path, output_mp4: Path, resolution: int = 1080) -> None:
    manifest_resolved = str(manifest_path.resolve()).replace("'", "''")
    frames_dir_resolved = str(manifest_path.parent.resolve()).replace("'", "''")
    output_resolved = str(output_mp4.resolve()).replace("'", "''")
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    if output_mp4.exists():
        output_mp4.unlink()

    ps_script = f"""
$ErrorActionPreference = 'Stop'
$manifest = Get-Content -LiteralPath '{manifest_resolved}' -Raw -Encoding UTF8 | ConvertFrom-Json
$framesDir = '{frames_dir_resolved}'
$outMp4 = '{output_resolved}'
$app = $null
$prs = $null
try {{
    $app = New-Object -ComObject PowerPoint.Application
    $prs = $app.Presentations.Add(0)
    $prs.PageSetup.SlideWidth = 960.0
    $prs.PageSetup.SlideHeight = 540.0
    $idx = 1
    foreach ($f in $manifest.frames) {{
        $slide = $prs.Slides.Add($idx, 12)
        $img = Join-Path $framesDir $f.filename
        [void]$slide.Shapes.AddPicture($img, 0, -1, 0, 0, 960.0, 540.0)
        $cap = [string]$f.caption
        if (-not [string]::IsNullOrWhiteSpace($cap)) {{
            $pill = $slide.Shapes.AddShape(5, 190.0, 4.0, 640.0, 20.0)
            $pill.Fill.Solid()
            $pill.Fill.ForeColor.RGB = 0x331D0F
            $pill.Line.Visible = 0
            $tf = $pill.TextFrame2
            $tf.WordWrap = 0
            $tf.MarginLeft = 10.0
            $tf.MarginRight = 10.0
            $tf.MarginTop = 2.0
            $tf.MarginBottom = 2.0
            $tf.TextRange.Text = $cap
            $tf.TextRange.Font.Name = 'Segoe UI'
            $tf.TextRange.Font.Size = 9.5
            $tf.TextRange.Font.Bold = -1
            $tf.TextRange.Font.Fill.ForeColor.RGB = 0xFFFFFF
        }}
        $slide.SlideShowTransition.AdvanceOnTime = -1
        $slide.SlideShowTransition.AdvanceTime = [double]$f.duration_s
        $idx++
    }}
    $prs.CreateVideo($outMp4, $true, 2, {int(resolution)}, 30, 85)
    $deadline = (Get-Date).AddSeconds(300)
    while ($prs.CreateVideoStatus -eq 1 -or $prs.CreateVideoStatus -eq 2) {{
        if ((Get-Date) -gt $deadline) {{ throw 'CreateVideo timeout (300 s).' }}
        Start-Sleep -Milliseconds 500
    }}
    if ($prs.CreateVideoStatus -ne 3 -or -not (Test-Path -LiteralPath $outMp4)) {{
        throw "CreateVideo fallo con estado $($prs.CreateVideoStatus)."
    }}
}} finally {{
    if ($null -ne $prs) {{ $prs.Close() }}
    if ($null -ne $app) {{ $app.Quit() }}
}}
"""
    encoded = base64.b64encode(ps_script.encode("utf-16le")).decode("ascii")
    res = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-EncodedCommand", encoded],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"PowerShell COM falló ({res.returncode}): {res.stderr.strip() or res.stdout.strip()}")


def assemble_mp4_from_frames(manifest_path: Path, output_mp4: Path, resolution: int = 1080) -> Path:
    """Ensambla los fotogramas PNG registrados en ``manifest_path`` a MP4 vía PowerPoint COM."""
    try:
        import win32com.client  # noqa: F401

        _export_mp4_via_win32com(manifest_path, output_mp4, resolution=resolution)
    except ImportError:
        _export_mp4_via_powershell_com(manifest_path, output_mp4, resolution=resolution)
    return output_mp4


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-mp4",
        type=Path,
        default=DEFAULT_OUTPUT_MP4,
        help="Ruta de salida del video MP4 (por defecto: docs/Video_demo_ViaVision_AI.mp4).",
    )
    parser.add_argument(
        "--frames-dir",
        type=Path,
        default=None,
        help="Directorio temporal para los fotogramas PNG (por defecto: carpeta temporal del sistema).",
    )
    parser.add_argument(
        "--try-webm",
        action="store_true",
        help="Intentar grabación .webm con Playwright antes de ensamblar los PNG.",
    )
    parser.add_argument(
        "--no-start-server",
        action="store_true",
        help="No iniciar Streamlit automáticamente; asumir servidor activo en VIAVISION_URL.",
    )
    parser.add_argument(
        "--frames-only",
        action="store_true",
        help="Solo capturar fotogramas PNG y manifest.json sin exportar MP4 vía PowerPoint COM.",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=1080,
        choices=(720, 1080),
        help="Resolución vertical del MP4 exportado por PowerPoint COM (720 o 1080).",
    )
    args = parser.parse_args()

    temp_ctx = None
    if args.frames_dir is None:
        temp_ctx = tempfile.TemporaryDirectory(prefix="viavision_demo_")
        work_dir = Path(temp_ctx.name)
    else:
        work_dir = args.frames_dir.resolve()
        work_dir.mkdir(parents=True, exist_ok=True)

    frames_dir = work_dir / "frames"
    webm_dir = work_dir / "webm"

    try:
        manifest_path, webm_path = record_frames(
            frames_dir=frames_dir,
            url=URL,
            try_webm=args.try_webm,
            webm_dir=webm_dir if args.try_webm else None,
            auto_server=not args.no_start_server,
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(
            f"Fotogramas capturados: {manifest['total_frames']} "
            f"(duración estimada {manifest['estimated_duration_s']} s) en {frames_dir}"
        )
        if webm_path:
            print(f"Video .webm capturado en {webm_path}")

        if not args.frames_only:
            out_mp4 = assemble_mp4_from_frames(manifest_path, args.output_mp4, resolution=args.resolution)
            print(f"Video MP4 generado: {out_mp4} ({out_mp4.stat().st_size} bytes)")
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


if __name__ == "__main__":
    main()
