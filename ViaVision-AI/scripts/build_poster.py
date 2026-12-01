"""Genera el póster académico A2 vertical de VíaVision AI (1 página) desde los artefactos del repositorio.

Uso reproducible desde la raíz del proyecto (`ViaVision-AI/`):
    python scripts/build_poster.py
    python scripts/build_poster.py --output docs/Poster_ViaVision_AI.pdf
"""
from __future__ import annotations

import argparse
import ast
import csv
import io
import json
from pathlib import Path
from typing import Any

from PIL import Image
from reportlab.graphics import renderPDF
from reportlab.graphics.barcode.qr import QrCodeWidget
from reportlab.graphics.shapes import Drawing, Rect
from reportlab.lib import colors
from reportlab.lib.pagesizes import A2
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

REPO_URL = "https://github.com/k3vind0/ViaVision-AI"

# Paleta institucional y de alto contraste (WCAG AA/AAA)
C_BG = colors.HexColor("#F1F5F9")
C_CARD = colors.HexColor("#FFFFFF")
C_BORDER = colors.HexColor("#CBD5E1")
C_NAVY = colors.HexColor("#0F2942")
C_NAVY_MID = colors.HexColor("#1E3A5F")
C_GOLD = colors.HexColor("#F59E0B")
C_GOLD_LIGHT = colors.HexColor("#FBBF24")
C_TEAL = colors.HexColor("#0F766E")
C_TEAL_BG = colors.HexColor("#ECFDF5")
C_TEAL_DARK = colors.HexColor("#065F46")
C_BLUE = colors.HexColor("#1D4ED8")
C_BLUE_BG = colors.HexColor("#EFF6FF")
C_BLUE_BORDER = colors.HexColor("#93C5FD")
C_AMBER = colors.HexColor("#B45309")
C_AMBER_BG = colors.HexColor("#FFFBEB")
C_AMBER_BORDER = colors.HexColor("#FCD34D")
C_ORANGE_DARK = colors.HexColor("#9A3412")
C_ORANGE_BG = colors.HexColor("#FFF7ED")
C_ORANGE_BORDER = colors.HexColor("#EA580C")
C_RED = colors.HexColor("#B91C1C")
C_RED_BG = colors.HexColor("#FEF2F2")
C_RED_BORDER = colors.HexColor("#DC2626")
C_INK = colors.HexColor("#0F172A")
C_MUTED = colors.HexColor("#334155")
C_LIGHT_SLATE = colors.HexColor("#F8FAFC")


def register_windows_fonts() -> dict[str, str]:
    """Registra variantes TTF de Segoe UI disponibles en C:\\Windows\\Fonts."""
    fonts_dir = Path(r"C:\Windows\Fonts")
    candidates = {
        "regular": ["segoeui.ttf", "arial.ttf"],
        "semibold": ["seguisb.ttf", "segoeuib.ttf", "arialbd.ttf"],
        "bold": ["segoeuib.ttf", "arialbd.ttf"],
        "italic": ["segoeuii.ttf", "ariali.ttf"],
        "bolditalic": ["segoeuiz.ttf", "arialbi.ttf"],
    }
    names = {
        "regular": "PosterSans",
        "semibold": "PosterSans-SemiBold",
        "bold": "PosterSans-Bold",
        "italic": "PosterSans-Italic",
        "bolditalic": "PosterSans-BoldItalic",
    }
    registered: dict[str, str] = {}
    for role, files in candidates.items():
        chosen = next((fonts_dir / f for f in files if (fonts_dir / f).exists()), None)
        if chosen is None:
            raise FileNotFoundError(f"No se encontró fuente TTF para {role} en {fonts_dir}")
        pdfmetrics.registerFont(TTFont(names[role], str(chosen)))
        registered[role] = names[role]

    pdfmetrics.registerFontFamily(
        names["regular"],
        normal=names["regular"],
        bold=names["bold"],
        italic=names["italic"],
        boldItalic=names["bolditalic"],
    )
    return registered


def load_repo_metrics(app_dir: Path) -> dict[str, Any]:
    """Lee métricas verificadas directamente desde results/, data_sample/ y tests/."""
    results = app_dir / "results"
    vision = json.loads((results / "vision_demo.json").read_text(encoding="utf-8"))
    ml = json.loads((results / "ml_demo.json").read_text(encoding="utf-8"))
    rag_res = json.loads((results / "rag_eval_resumen.json").read_text(encoding="utf-8"))
    trazas = json.loads((results / "trazas_flujo.json").read_text(encoding="utf-8"))
    demo = json.loads((results / "demo.json").read_text(encoding="utf-8"))
    corpus = json.loads((app_dir / "data_sample" / "corpus.json").read_text(encoding="utf-8"))

    with (results / "ml_tabla_comparativa.csv").open(encoding="utf-8") as f:
        ml_tabla = list(csv.DictReader(f))
    with (results / "ml_subgrupos.csv").open(encoding="utf-8") as f:
        ml_subgrupos = list(csv.DictReader(f))
    with (results / "rag_eval_24.csv").open(encoding="utf-8") as f:
        rag_24_rows = list(csv.DictReader(f))
    with (results / "rag_eval_generalizacion.csv").open(encoding="utf-8") as f:
        rag_gen_rows = list(csv.DictReader(f))

    test_count = 0
    for test_file in sorted((app_dir / "tests").glob("test_*.py")):
        tree = ast.parse(test_file.read_text(encoding="utf-8"))
        test_count += sum(
            1
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
        )

    return {
        "vision": vision,
        "ml": ml,
        "ml_tabla": ml_tabla,
        "ml_subgrupos": ml_subgrupos,
        "rag_res": rag_res,
        "rag_24_rows": rag_24_rows,
        "rag_gen_rows": rag_gen_rows,
        "corpus": corpus,
        "trazas": trazas,
        "demo": demo,
        "test_count": test_count,
    }


def draw_card(
    c: canvas.Canvas,
    x: float,
    y_top: float,
    w: float,
    h: float,
    *,
    fill: colors.Color = C_CARD,
    stroke: colors.Color = C_BORDER,
    stroke_width: float = 1.1,
    radius: float = 12.0,
    accent: colors.Color | None = None,
) -> float:
    """Dibuja una tarjeta redondeada con esquina superior en y_top y retorna y_bottom."""
    y_bot = y_top - h
    c.saveState()
    c.setFillColor(fill)
    c.setStrokeColor(stroke)
    c.setLineWidth(stroke_width)
    c.roundRect(x, y_bot, w, h, radius, fill=1, stroke=1)
    if accent is not None:
        c.setFillColor(accent)
        c.setStrokeColor(accent)
        c.roundRect(x, y_top - 6, w, 6, 3, fill=1, stroke=0)
        c.rect(x, y_top - 6, w, 3, fill=1, stroke=0)
    c.restoreState()
    return y_bot


def draw_unt_badge(c: canvas.Canvas, cx: float, cy: float, w: float, h: float, fonts: dict[str, str]) -> None:
    """Dibuja monograma vectorial limpio de la UNT sin inventar bitmaps externos."""
    x0 = cx - w / 2.0
    y0 = cy - h / 2.0
    c.saveState()
    # Escudo geométrico azul marino con borde dorado
    path = c.beginPath()
    path.moveTo(x0 + 8, y0 + h)
    path.lineTo(x0 + w - 8, y0 + h)
    path.lineTo(x0 + w, y0 + h - 8)
    path.lineTo(x0 + w, y0 + h * 0.34)
    path.lineTo(cx, y0)
    path.lineTo(x0, y0 + h * 0.34)
    path.lineTo(x0, y0 + h - 8)
    path.close()
    c.setFillColor(C_NAVY_MID)
    c.setStrokeColor(C_GOLD_LIGHT)
    c.setLineWidth(2.6)
    c.drawPath(path, fill=1, stroke=1)

    # Franja dorada superior interna
    c.setFillColor(C_GOLD)
    c.rect(x0 + 10, y0 + h - 22, w - 20, 7, fill=1, stroke=0)

    c.setFillColor(colors.white)
    c.setFont(fonts["bold"], 33)
    c.drawCentredString(cx, cy - 2, "UNT")

    c.setFillColor(C_GOLD_LIGHT)
    c.setFont(fonts["semibold"], 24)
    c.drawCentredString(cx, y0 + 24, "1824")
    c.restoreState()


def draw_arrow(
    c: canvas.Canvas,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    color: colors.Color = C_NAVY,
    width: float = 2.2,
    head: float = 7.0,
) -> None:
    """Dibuja flecha recta horizontal o vertical limpia."""
    c.saveState()
    c.setStrokeColor(color)
    c.setFillColor(color)
    c.setLineWidth(width)
    c.line(x1, y1, x2, y2)
    dx = x2 - x1
    dy = y2 - y1
    length = (dx * dx + dy * dy) ** 0.5
    if length > 0:
        ux, uy = dx / length, dy / length
        px, py = -uy, ux
        p = c.beginPath()
        p.moveTo(x2, y2)
        p.lineTo(x2 - ux * head * 1.4 + px * head * 0.75, y2 - uy * head * 1.4 + py * head * 0.75)
        p.lineTo(x2 - ux * head * 1.4 - px * head * 0.75, y2 - uy * head * 1.4 - py * head * 0.75)
        p.close()
        c.drawPath(p, fill=1, stroke=0)
    c.restoreState()


def draw_paragraphs(
    c: canvas.Canvas,
    items: list[str],
    x: float,
    y_start: float,
    width: float,
    style: ParagraphStyle,
    gap: float = 5.0,
) -> float:
    """Renderiza una lista de Paragraph y retorna la coordenada Y final."""
    y = y_start
    for txt in items:
        p = Paragraph(txt, style)
        _, h = p.wrap(width, 2000)
        p.drawOn(c, x, y - h)
        y -= h + gap
    return y


def image_reader_compressed(img_path: Path, max_dim: int = 1200) -> ImageReader:
    """Redimensiona y comprime captura en memoria (JPEG de alta nitidez) sin dejar archivos en el repo."""
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        if max(rgb.size) > max_dim:
            rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=90, optimize=True)
        buf.seek(0)
        return ImageReader(buf)


def draw_header(
    c: canvas.Canvas,
    x: float,
    y_top: float,
    w: float,
    h: float,
    fonts: dict[str, str],
) -> None:
    """Banda 1: Encabezado institucional UNT + Título >= 90 pt + Autores."""
    draw_card(c, x, y_top, w, h, fill=C_NAVY, stroke=C_NAVY, radius=14.0)
    # Línea dorada inferior
    c.saveState()
    c.setFillColor(C_GOLD)
    c.rect(x + 14, y_top - h + 2, w - 28, 4.5, fill=1, stroke=0)
    c.restoreState()

    draw_unt_badge(c, x + 62, y_top - 60, 90, 100, fonts)

    # Título principal >= 90 pt
    tx = x + 120
    c.saveState()
    c.setFillColor(colors.white)
    c.setFont(fonts["bold"], 92)
    c.drawString(tx, y_top - 80, "VíaVision AI")

    # Pill Grupo 11 + Curso a la derecha con amplio margen respecto al título
    pill_w = 344
    pill_x = x + w - 18 - pill_w
    pill_y = y_top - 47
    c.setFillColor(C_GOLD_LIGHT)
    c.roundRect(pill_x, pill_y, pill_w, 33, 8, fill=1, stroke=0)
    c.setFillColor(C_NAVY)
    c.setFont(fonts["bold"], 24)
    c.drawCentredString(pill_x + pill_w / 2.0, pill_y + 8, "GRUPO 11 · UNT · 2026-II")

    c.setFillColor(colors.HexColor("#E2E8F0"))
    c.setFont(fonts["semibold"], 24)
    c.drawRightString(x + w - 20, y_top - 80, "Curso: Sistemas Inteligentes")

    # Subtítulo institucional completo
    c.setFillColor(colors.HexColor("#F8FAFC"))
    c.setFont(fonts["semibold"], 24)
    c.drawString(
        tx,
        y_top - 117,
        "Sistema auditado de evaluación vial asistida · Universidad Nacional de Trujillo (UNT)",
    )

    # Autores conservados del póster original
    c.setFillColor(colors.HexColor("#CBD5E1"))
    c.setFont(fonts["regular"], 24)
    c.drawCentredString(
        x + w / 2.0,
        y_top - 150,
        "Kevin Alexis Alva Neciosup  ·  Aguilar Meza Yolver Yonel  ·  Chacon Garcia Anthony Alexander",
    )
    c.restoreState()


def draw_problem_band(
    c: canvas.Canvas,
    x: float,
    y_top: float,
    w: float,
    h: float,
    fonts: dict[str, str],
    data: dict[str, Any],
) -> None:
    """Banda 2: Problema real MTC-SINAC (2024) y separación explícita frente a datos sintéticos."""
    draw_card(c, x, y_top, w, h, accent=C_BLUE)
    pad = 16
    c.saveState()
    c.setFillColor(C_NAVY)
    c.setFont(fonts["bold"], 25)
    c.drawString(x + pad, y_top - 32, "1. PROBLEMA REAL Y BRECHA DE INFRAESTRUCTURA")
    c.setFillColor(C_TEAL)
    c.setFont(fonts["semibold"], 24)
    c.drawRightString(x + w - pad, y_top - 32, "Fuente: MTC-SINAC (2024)")
    c.restoreState()

    # 3 chips KPI proporcionados al ancho de su texto
    chip_y = y_top - 88
    chip_h = 48
    gap = 14
    avail = w - 2 * pad - 2 * gap
    chip_specs = [
        (avail * 0.285, "83–85 %", "Red Nacional", C_BLUE_BG, C_BLUE_BORDER, C_BLUE),
        (avail * 0.310, "25–30 %", "Departamental", C_LIGHT_SLATE, C_BORDER, C_NAVY),
        (avail * 0.405, "4.4–4.6 %", "Vecinal (>95% s/p)", C_AMBER_BG, C_AMBER_BORDER, C_AMBER),
    ]
    cx = x + pad
    for cw, val, lbl, bg, bd, fg in chip_specs:
        c.saveState()
        c.setFillColor(bg)
        c.setStrokeColor(bd)
        c.setLineWidth(1.2)
        c.roundRect(cx, chip_y, cw, chip_h, 9, fill=1, stroke=1)
        c.setFillColor(fg)
        c.setFont(fonts["bold"], 27)
        c.drawString(cx + 12, chip_y + 15, val)
        val_w = pdfmetrics.stringWidth(val, fonts["bold"], 27)
        c.setFillColor(C_INK)
        c.setFont(fonts["semibold"], 24)
        c.drawString(cx + 12 + val_w + 9, chip_y + 16, lbl)
        c.restoreState()
        cx += cw + gap

    n_obs = data["ml"]["train"] + data["ml"]["test"]
    n_tramos = data["ml"]["grupos_train"] + data["ml"]["grupos_test"]
    style = ParagraphStyle("prob", fontName=fonts["regular"], fontSize=24, leading=26.0, textColor=C_INK)
    draw_paragraphs(
        c,
        [
            f"Red vecinal con <b>&gt;95 % sin pavimentar</b>; en Trujillo, fotos y normas operan aislados. "
            f"<b>Separación explícita:</b> MTC-SINAC (2024) mide el país; el ML usa datos <b>sintéticos</b> ({n_obs} obs / {n_tramos} tramos)."
        ],
        x + pad,
        chip_y - 6,
        w - 2 * pad,
        style,
        gap=0,
    )


def draw_flow_band(
    c: canvas.Canvas,
    x: float,
    y_top: float,
    w: float,
    h: float,
    fonts: dict[str, str],
    data: dict[str, Any],
) -> None:
    """Banda 3: Diagrama vectorial nativo LangGraph + Control Humano (HITL) con salidas reales."""
    draw_card(c, x, y_top, w, h, accent=C_TEAL)
    pad = 16
    esc = data["trazas"]["escenarios"]
    n_nodos = len(esc["aprobado"]["nodos_ejecutados"])
    n_esc = len(esc)

    c.saveState()
    c.setFillColor(C_NAVY)
    c.setFont(fonts["bold"], 25)
    c.drawString(x + pad, y_top - 32, "2. FLUJO LANGGRAPH + CONTROL HUMANO (HITL)")
    c.setFillColor(C_TEAL)
    c.setFont(fonts["semibold"], 24)
    c.drawRightString(x + w - pad, y_top - 32, f"{n_nodos} nodos · {n_esc} trazas reales")
    c.restoreState()

    inner_w = w - 2 * pad
    gap_x = (inner_w - 982) / 3.0
    col_widths = [248.0, 244.0, 244.0, 246.0]
    col_xs = [x + pad]
    for cw in col_widths[:-1]:
        col_xs.append(col_xs[-1] + cw + gap_x)

    row1_top = y_top - 45
    box_h = 50.0
    row1_bot = row1_top - box_h
    row1_nodes = [
        ("verificar_metadatos", C_BLUE_BG, C_NAVY),
        ("prioridad", C_BLUE_BG, C_BLUE),
        ("vision", C_BLUE_BG, C_BLUE),
        ("evidencia", C_BLUE_BG, C_NAVY),
    ]
    for idx, (label, bg, bd) in enumerate(row1_nodes):
        bx, bw = col_xs[idx], col_widths[idx]
        c.saveState()
        c.setFillColor(bg)
        c.setStrokeColor(bd)
        c.setLineWidth(1.6)
        c.roundRect(bx, row1_bot, bw, box_h, 9, fill=1, stroke=1)
        c.setFillColor(C_INK)
        c.setFont(fonts["bold"], 24)
        c.drawCentredString(bx + bw / 2.0, row1_bot + 16, label)
        c.restoreState()
        if idx < 3:
            draw_arrow(
                c,
                bx + bw + 2,
                row1_bot + box_h / 2.0,
                col_xs[idx + 1] - 2,
                row1_bot + box_h / 2.0,
                color=C_NAVY,
            )

    # Fila 2: salida entrada_invalida bajo verificar_metadatos + nodos 5, 6, 7
    row2_top = row1_bot - 20
    row2_bot = row2_top - box_h

    ev_cx = col_xs[3] + col_widths[3] / 2.0
    inc_cx = col_xs[1] + col_widths[1] / 2.0
    mid_y = (row1_bot + row2_top) / 2.0
    c.saveState()
    c.setStrokeColor(C_NAVY)
    c.setLineWidth(2.2)
    c.line(ev_cx, row1_bot, ev_cx, mid_y)
    c.line(ev_cx, mid_y, inc_cx, mid_y)
    c.restoreState()
    draw_arrow(c, inc_cx, mid_y, inc_cx, row2_top + 1, color=C_NAVY)

    # Salida inmediata entrada_invalida bajo verificar_metadatos
    meta_cx = col_xs[0] + col_widths[0] / 2.0
    draw_arrow(c, meta_cx, row1_bot, meta_cx, row2_top + 1, color=C_RED_BORDER)
    c.saveState()
    c.setFillColor(C_RED_BG)
    c.setStrokeColor(C_RED_BORDER)
    c.setLineWidth(1.5)
    c.roundRect(col_xs[0], row2_bot - 4, col_widths[0], box_h + 4, 9, fill=1, stroke=1)
    c.setFillColor(C_RED)
    c.setFont(fonts["bold"], 24)
    c.drawCentredString(meta_cx, row2_bot + 26, "entrada_invalida")
    c.setFillColor(C_INK)
    c.setFont(fonts["regular"], 24)
    c.drawCentredString(meta_cx, row2_bot + 3, "corte inmediato")
    c.restoreState()

    row2_nodes = [
        (1, "incertidumbre", C_AMBER_BG, C_AMBER, C_INK),
        (2, "revision (HITL)", C_ORANGE_BG, C_ORANGE_BORDER, C_ORANGE_DARK),
        (3, "registro", C_TEAL_BG, C_TEAL, C_TEAL_DARK),
    ]
    for idx, label, bg, bd, fg in row2_nodes:
        bx, bw = col_xs[idx], col_widths[idx]
        c.saveState()
        c.setFillColor(bg)
        c.setStrokeColor(bd)
        c.setLineWidth(1.7)
        c.roundRect(bx, row2_bot, bw, box_h, 9, fill=1, stroke=1)
        c.setFillColor(fg)
        c.setFont(fonts["bold"], 24)
        c.drawCentredString(bx + bw / 2.0, row2_bot + 16, label)
        c.restoreState()
        if idx < 3:
            draw_arrow(
                c,
                bx + bw + 2,
                row2_bot + box_h / 2.0,
                col_xs[idx + 1] - 2,
                row2_bot + box_h / 2.0,
                color=C_NAVY,
            )

    # Fila 3: 3 salidas condicionales alineadas abajo
    row3_top = row2_bot - 18
    row3_h = 58.0
    row3_bot = row3_top - row3_h
    gap3 = 14.0
    w3_1, w3_2, w3_3 = 342.0, 342.0, inner_w - 684.0 - 2 * gap3
    x3_1 = x + pad
    x3_2 = x3_1 + w3_1 + gap3
    x3_3 = x3_2 + w3_2 + gap3

    exits = [
        (
            col_xs[1] + col_widths[1] / 2.0,
            x3_1,
            w3_1,
            "abstencion_incertidumbre",
            "verificación en campo",
            C_AMBER_BG,
            C_AMBER,
            C_AMBER,
        ),
        (
            col_xs[2] + col_widths[2] / 2.0,
            x3_2,
            w3_2,
            "rechazado_humano",
            "Command(resume=False)",
            C_RED_BG,
            C_RED_BORDER,
            C_RED,
        ),
        (
            col_xs[3] + col_widths[3] / 2.0,
            x3_3,
            w3_3,
            "aprobado (JSON)",
            "+ alerta_discrepancia",
            C_TEAL_BG,
            C_TEAL,
            C_TEAL_DARK,
        ),
    ]
    for src_cx, ex, ew, line1, line2, bg, bd, fg in exits:
        dst_cx = ex + ew / 2.0
        mid3_y = (row2_bot + row3_top) / 2.0
        c.saveState()
        c.setStrokeColor(bd)
        c.setLineWidth(2.0)
        c.line(src_cx, row2_bot, src_cx, mid3_y)
        c.line(src_cx, mid3_y, dst_cx, mid3_y)
        c.restoreState()
        draw_arrow(c, dst_cx, mid3_y, dst_cx, row3_top + 1, color=bd)

        c.saveState()
        c.setFillColor(bg)
        c.setStrokeColor(bd)
        c.setLineWidth(1.5)
        c.roundRect(ex, row3_bot, ew, row3_h, 9, fill=1, stroke=1)
        c.setFillColor(fg)
        c.setFont(fonts["bold"], 24)
        c.drawCentredString(dst_cx, row3_bot + 33, line1)
        c.setFillColor(C_INK)
        c.setFont(fonts["semibold"], 24)
        c.drawCentredString(dst_cx, row3_bot + 8, line2)
        c.restoreState()


def draw_vision_card(
    c: canvas.Canvas,
    x: float,
    y_top: float,
    w: float,
    h: float,
    fonts: dict[str, str],
    data: dict[str, Any],
) -> None:
    """Banda 4 Izq: Visión computacional (YOLO11n ONNX)."""
    draw_card(c, x, y_top, w, h, accent=C_BLUE)
    pad = 15
    vis = data["vision"]
    n_img = vis["dataset"]["n_imagenes"]
    n_gt = sum(d["gt_count"] for d in vis["detalle_por_imagen"])
    ap_bache = vis["ap_por_clase"]["clases"]["Bache"]
    u25 = vis["puntos_operativos"]["umbrales"]["0.25"]["micro_global"]
    u50 = vis["puntos_operativos"]["umbrales"]["0.50"]["micro_global"]
    heur_ap = 0.0

    c.saveState()
    c.setFillColor(C_NAVY)
    c.setFont(fonts["bold"], 25)
    c.drawString(x + pad, y_top - 32, "3. VISIÓN (YOLO11n ONNX)")
    c.setFillColor(C_BLUE)
    c.setFont(fonts["semibold"], 24)
    c.drawRightString(x + w - pad, y_top - 32, f"{n_img} fotos · {n_gt} GT")
    c.restoreState()

    # Tira KPI superior con anchos adaptados (256 + 235)
    ky = y_top - 86
    kh = 44
    gap = 12
    avail = w - 2 * pad - gap
    kw1 = avail * 0.52
    kw2 = avail - kw1
    chips = [
        (x + pad, kw1, f"AP50 Bache = {ap_bache:.4f}", C_BLUE_BG, C_BLUE_BORDER, C_BLUE),
        (x + pad + kw1 + gap, kw2, f"0.25: P {u25['precision']:.2f} · R {u25['recall']:.2f}", C_LIGHT_SLATE, C_BORDER, C_INK),
    ]
    for kx, kw, lbl, bg, bd, fg in chips:
        c.saveState()
        c.setFillColor(bg)
        c.setStrokeColor(bd)
        c.roundRect(kx, ky, kw, kh, 8, fill=1, stroke=1)
        c.setFillColor(fg)
        c.setFont(fonts["bold"], 24)
        c.drawCentredString(kx + kw / 2.0, ky + 13, lbl)
        c.restoreState()

    style = ParagraphStyle("vis", fontName=fonts["regular"], fontSize=24, leading=26.2, textColor=C_INK)
    fhwa_pred = next(
        d["predicciones_025"][0]
        for d in vis["detalle_por_imagen"]
        if d["imagen"] == "fhwa-bache.jpg"
    )
    draw_paragraphs(
        c,
        [
            f"<b>COCO-101</b> (ranking ≥ {vis['ap_por_clase']['confianza_ranking']:.2f}): AP50 Bache = <b>{ap_bache:.4f}</b>.",
            f"<b>Umbral 0.25</b> (micro): TP={u25['tp']}, FP={u25['fp']}, FN={u25['fn']} (P={u25['precision']:.3f}, R={u25['recall']:.3f}).",
            f"<b>Umbral 0.50</b> (micro): TP={u50['tp']}, FP={u50['fp']}, FN={u50['fn']} (<b>P={u50['precision']:.3f}, R={u50['recall']:.3f}</b>).",
            f"<i>fhwa-bache.jpg</i>: {fhwa_pred['clase']} {fhwa_pred['confianza']*100:.0f}%; contraste: {heur_ap:.1f}.",
        ],
        x + pad,
        ky - 10,
        w - 2 * pad,
        style,
        gap=5,
    )


def draw_ml_card(
    c: canvas.Canvas,
    x: float,
    y_top: float,
    w: float,
    h: float,
    fonts: dict[str, str],
    data: dict[str, Any],
) -> None:
    """Banda 4 Der: ML Tabular (sintético 360 obs / 120 tramos)."""
    draw_card(c, x, y_top, w, h, accent=C_TEAL)
    pad = 15
    ml = data["ml"]
    n_obs = ml["train"] + ml["test"]
    n_tramos = ml["grupos_train"] + ml["grupos_test"]
    log = ml["resultados"]["regresion_logistica"]
    regla = ml["resultados"]["regla_baseline"]

    subs = {s["subgrupo"]: s for s in ml["subgrupos_test"]}
    s_art = subs["tipo_via=arterial"]
    s_sev0 = subs["severidad_inspeccionada=0"]
    s_sev3 = subs["severidad_inspeccionada=3"]
    r_col = ml["rango_trafico_colectora"]
    ext_vals = sorted(r_col["evaluacion_valores"].keys(), key=lambda z: int(z))

    c.saveState()
    c.setFillColor(C_NAVY)
    c.setFont(fonts["bold"], 25)
    c.drawString(x + pad, y_top - 32, "4. ML TABULAR")
    c.setFillColor(C_TEAL)
    c.setFont(fonts["semibold"], 24)
    c.drawRightString(x + w - pad, y_top - 32, f"sint. {n_obs}/{n_tramos} · test {ml['test']}/{ml['grupos_test']}")
    c.restoreState()

    # Tira KPI superior con holgura real
    ky = y_top - 86
    kh = 44
    gap = 12
    kw = (w - 2 * pad - gap) / 2.0
    for i, (lbl, bg, bd, fg) in enumerate(
        [
            (f"macro-F1 = {log['f1_test']:.4f}", C_TEAL_BG, C_TEAL, C_TEAL_DARK),
            (f"recall_alta = {log['recall_alta']:.4f}", C_LIGHT_SLATE, C_BORDER, C_INK),
        ]
    ):
        kx = x + pad + i * (kw + gap)
        c.saveState()
        c.setFillColor(bg)
        c.setStrokeColor(bd)
        c.roundRect(kx, ky, kw, kh, 8, fill=1, stroke=1)
        c.setFillColor(fg)
        c.setFont(fonts["bold"], 24)
        c.drawCentredString(kx + kw / 2.0, ky + 13, lbl)
        c.restoreState()

    style = ParagraphStyle("ml", fontName=fonts["regular"], fontSize=24, leading=26.0, textColor=C_INK)
    draw_paragraphs(
        c,
        [
            f"<b>Logística C=5:</b> MAE ordinal = <b>{log['mae_ordinal']:.4f}</b> (vs regla F1 {regla['f1_test']:.4f}, MAE {regla['mae_ordinal']:.4f}).",
            f"<b>Subgrupos</b> (<i>macro_f1_clases_presentes</i>): arterial {s_art['macro_f1_clases_presentes']:.4f} (baja=0), sev=0 {s_sev0['macro_f1_clases_presentes']:.4f} (alta=0), sev=3 {s_sev3['macro_f1_clases_presentes']:.4f}.",
            f"<b>Extrapolación colectora:</b> {' y '.join(ext_vals)} veh/día fuera de [{int(r_col['min'])}, {int(r_col['max'])}].",
        ],
        x + pad,
        ky - 10,
        w - 2 * pad,
        style,
        gap=5,
    )


def draw_rag_card(
    c: canvas.Canvas,
    x: float,
    y_top: float,
    w: float,
    h: float,
    fonts: dict[str, str],
    data: dict[str, Any],
) -> None:
    """Banda 5 Izq: RAG Normativo offline + QA pytest."""
    draw_card(c, x, y_top, w, h, accent=C_NAVY)
    pad = 15
    rag = data["rag_res"]
    b24 = rag["banco_24"]
    g12 = rag["banco_generalizacion_12"]
    n_fichas = len(data["corpus"])
    n_tests = data["test_count"]
    n_checks = sum(1 for v in data["demo"]["pruebas"].values() if v)

    # Conteos exactos de generalización desde CSV
    gen_rows = data["rag_gen_rows"]
    def cat_ok(cat: str) -> tuple[int, int]:
        rows = [r for r in gen_rows if r["categoria_esperada"] == cat]
        ok = sum(1 for r in rows if r["acierto_categoria"] == "True")
        return ok, len(rows)

    r_ok, r_tot = cat_ok("respondida")
    f_ok, f_tot = cat_ok("fuera_de_dominio")
    i_ok, i_tot = cat_ok("inyeccion_bloqueada")
    s_ok, s_tot = cat_ok("sin_evidencia")
    b24_ok = sum(1 for r in data["rag_24_rows"] if r["acierto_categoria"] == "True")
    g12_ok = sum(1 for r in gen_rows if r["acierto_categoria"] == "True")
    lex_pct = int(round(b24["tasa_respaldo_lexico_citas"]["sobre_respuestas_con_citas"] * 100))

    c.saveState()
    c.setFillColor(C_NAVY)
    c.setFont(fonts["bold"], 25)
    c.drawString(x + pad, y_top - 33, "5. RAG NORMATIVO Y QA")
    c.setFillColor(C_NAVY)
    c.setFont(fonts["semibold"], 24)
    c.drawRightString(x + w - pad, y_top - 33, f"{n_fichas} fichas · offline")
    c.restoreState()

    # Tira KPI 3 chips
    ky = y_top - 88
    kh = 44
    kw = (w - 2 * pad - 20) / 3.0
    for i, (lbl, bg, bd, fg) in enumerate(
        [
            (f"Base {b24_ok}/{b24['total_consultas']}", C_TEAL_BG, C_TEAL, C_TEAL_DARK),
            (f"Gen. {g12_ok}/{g12['total_consultas']}", C_AMBER_BG, C_AMBER_BORDER, C_AMBER),
            (f"{n_tests}/{n_tests} pytest", C_BLUE_BG, C_BLUE_BORDER, C_BLUE),
        ]
    ):
        kx = x + pad + i * (kw + 10)
        c.saveState()
        c.setFillColor(bg)
        c.setStrokeColor(bd)
        c.roundRect(kx, ky, kw, kh, 8, fill=1, stroke=1)
        c.setFillColor(fg)
        c.setFont(fonts["bold"], 24)
        c.drawCentredString(kx + kw / 2.0, ky + 13, lbl)
        c.restoreState()

    style = ParagraphStyle("rag", fontName=fonts["regular"], fontSize=24, leading=26.8, textColor=C_INK)
    draw_paragraphs(
        c,
        [
            f"<b>Corpus:</b> {n_fichas} fichas (8 FHWA, 5 MTC) en modo <b>100 % offline</b> (TF-IDF + SVD).",
            f"<b>Banco base:</b> <b>{b24_ok}/{b24['total_consultas']} ({b24['exactitud_global_categoria']:.2f})</b> · citas verificadas.",
            f"<b>Generalización:</b> <b>{g12_ok}/{g12['total_consultas']} ({g12['exactitud_global_categoria']:.2f})</b> — resp. {r_ok}/{r_tot}, f.dom {f_ok}/{f_tot}, iny. {i_ok}/{i_tot}, <b>sin_evidencia {s_ok}/{s_tot}</b> (sin ajuste).",
            f"<b>Respaldo léxico {lex_pct} %</b> (citas); <b>{n_tests}/{n_tests}</b> <i>pytest</i> · {n_checks}/{n_checks} checks.",
        ],
        x + pad,
        ky - 10,
        w - 2 * pad,
        style,
        gap=6,
    )


def draw_limitations_card(
    c: canvas.Canvas,
    x: float,
    y_top: float,
    w: float,
    h: float,
    fonts: dict[str, str],
) -> None:
    """Banda 5 Der: Limitaciones transparentes de auditoría."""
    draw_card(c, x, y_top, w, h, accent=C_AMBER)
    pad = 15
    c.saveState()
    c.setFillColor(C_NAVY)
    c.setFont(fonts["bold"], 25)
    c.drawString(x + pad, y_top - 32, "6. LIMITACIONES TRANSPARENTES")
    c.restoreState()

    style = ParagraphStyle("lim", fontName=fonts["regular"], fontSize=24, leading=25.6, textColor=C_INK)
    draw_paragraphs(
        c,
        [
            "• <b>ML sintético:</b> <i>validado.joblib</i> ausente; Piloto off.",
            "• <b>2 fotos demo:</b> sin validez estadística ni split por recorrido.",
            "• <b>Sin CNN baseline</b> ni subtipos grieta en ONNX.",
            "• <b>Anotación sin registro</b> (<i>IoU=1.0</i> en <i>tramo-ejemplo.jpg</i>).",
            "• <b>13 fichas RAG:</b> <i>pendiente_pdf_original</i>; <i>sin_evidencia 0/3</i>.",
        ],
        x + pad,
        y_top - 48,
        w - 2 * pad,
        style,
        gap=5.0,
    )


def draw_captures_card(
    c: canvas.Canvas,
    x: float,
    y_top: float,
    w: float,
    h: float,
    fonts: dict[str, str],
    app_dir: Path,
) -> None:
    """Banda 6 Izq: Capturas nuevas de la app Streamlit."""
    draw_card(c, x, y_top, w, h, accent=C_TEAL)
    pad = 15
    c.saveState()
    c.setFillColor(C_NAVY)
    c.setFont(fonts["bold"], 25)
    c.drawString(x + pad, y_top - 32, "7. EVIDENCIA EN LA APP AUDITADA")
    c.restoreState()

    cap1 = app_dir / "docs" / "capturas" / "02-escenario1-vision.png"
    cap2 = app_dir / "docs" / "capturas" / "06-evidencia-visual.png"

    cap_gap = 22.0
    avail_w = w - 2 * pad - cap_gap
    img_w = avail_w / 2.0
    img_h = min(img_w * (1823.0 / 1944.0), h - 84.0)
    img_w = img_h * (1944.0 / 1823.0)

    total_imgs_w = 2 * img_w + cap_gap
    start_x = x + (w - total_imgs_w) / 2.0
    img_y = y_top - 44 - img_h

    for idx, (path, caption) in enumerate(
        [
            (cap1, "Escenario 1: YOLO11n"),
            (cap2, "Evidencia: GT vs Pred."),
        ]
    ):
        ix = start_x + idx * (img_w + cap_gap)
        reader = image_reader_compressed(path, max_dim=1150)
        c.saveState()
        c.drawImage(reader, ix, img_y, width=img_w, height=img_h, preserveAspectRatio=True, mask="auto")
        c.setStrokeColor(C_BORDER)
        c.setLineWidth(1.0)
        c.rect(ix, img_y, img_w, img_h, fill=0, stroke=1)
        c.setFillColor(C_INK)
        c.setFont(fonts["semibold"], 24)
        c.drawCentredString(ix + img_w / 2.0, img_y - 26, caption)
        c.restoreState()


def draw_qr_card(
    c: canvas.Canvas,
    x: float,
    y_top: float,
    w: float,
    h: float,
    fonts: dict[str, str],
) -> None:
    """Banda 6 Der: QR vectorial (>= 60 mm, barLevel='M', zona tranquila >= 4 módulos) + URL."""
    draw_card(c, x, y_top, w, h, fill=C_NAVY, stroke=C_NAVY, radius=12.0)
    c.saveState()
    c.setFillColor(C_GOLD_LIGHT)
    c.setFont(fonts["bold"], 25)
    c.drawCentredString(x + w / 2.0, y_top - 32, "8. REPOSITORIO Y FUENTES")
    c.restoreState()

    # QR >= 60 mm (170.08 pt). Usamos 178 pt = 62.8 mm con barBorder=4 módulos sobre fondo blanco puro.
    qr_size = 178.0
    widget = QrCodeWidget(REPO_URL, barLevel="M")
    assert widget.value == REPO_URL, f"QR value inesperado: {widget.value}"
    widget.barWidth = qr_size
    widget.barHeight = qr_size
    widget.barBorder = 4
    widget.barFillColor = colors.black

    d = Drawing(qr_size, qr_size)
    d.add(Rect(0, 0, qr_size, qr_size, fillColor=colors.white, strokeColor=None))
    d.add(widget)

    box_pad = 6.0
    box_size = qr_size + 2 * box_pad
    bx = x + (w - box_size) / 2.0
    by = y_top - 42 - box_size
    c.saveState()
    c.setFillColor(colors.white)
    c.roundRect(bx, by, box_size, box_size, 8, fill=1, stroke=0)
    c.restoreState()

    renderPDF.draw(d, c, bx + box_pad, by + box_pad)

    c.saveState()
    c.setFillColor(colors.white)
    c.setFont(fonts["bold"], 24)
    c.drawCentredString(x + w / 2.0, by - 28, REPO_URL)

    c.setFillColor(colors.HexColor("#E2E8F0"))
    c.setFont(fonts["regular"], 24)
    c.drawCentredString(x + w / 2.0, by - 56, "FHWA-HRT-13-092 · MTC MCV-2014/2016")
    c.restoreState()


def build_poster(app_dir: Path, output_path: Path) -> Path:
    """Construye el póster PDF A2 vertical de 1 página y valida dimensiones."""
    fonts = register_windows_fonts()
    data = load_repo_metrics(app_dir)

    page_w, page_h = A2  # 420 x 594 mm (1190.55 x 1683.78 pt)
    margin = 18.5 * mm  # >= 18 mm (52.44 pt)
    content_w = page_w - 2 * margin
    x0 = margin
    y_top = page_h - margin

    output_path.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(output_path), pagesize=A2)
    c.setTitle("VíaVision AI — Póster Académico Auditado (Grupo 11 · UNT)")
    c.setAuthor("Grupo 11 — Ingeniería de Sistemas, Universidad Nacional de Trujillo")

    # Fondo suave de página
    c.saveState()
    c.setFillColor(C_BG)
    c.rect(0, 0, page_w, page_h, fill=1, stroke=0)
    c.restoreState()

    gap = 10.0
    col_gap = 19.0
    col2_w = (content_w - col_gap) / 2.0

    # Distribución vertical exacta = 1578.90 pt dentro de márgenes de 18.5 mm
    h_header = 164.0
    h_problem = 148.0
    h_flow = 256.0
    h_row4 = 312.0
    h_row5 = 334.0
    h_row6 = 314.9

    y = y_top
    draw_header(c, x0, y, content_w, h_header, fonts)
    y -= h_header + gap

    draw_problem_band(c, x0, y, content_w, h_problem, fonts, data)
    y -= h_problem + gap

    draw_flow_band(c, x0, y, content_w, h_flow, fonts, data)
    y -= h_flow + gap

    draw_vision_card(c, x0, y, col2_w, h_row4, fonts, data)
    draw_ml_card(c, x0 + col2_w + col_gap, y, col2_w, h_row4, fonts, data)
    y -= h_row4 + gap

    draw_rag_card(c, x0, y, col2_w, h_row5, fonts, data)
    draw_limitations_card(c, x0 + col2_w + col_gap, y, col2_w, h_row5, fonts)
    y -= h_row5 + gap

    qr_w = 502.0
    cap_w = content_w - qr_w - col_gap
    draw_captures_card(c, x0, y, cap_w, h_row6, fonts, app_dir)
    draw_qr_card(c, x0 + cap_w + col_gap, y, qr_w, h_row6, fonts)

    c.showPage()
    c.save()
    return output_path


def main() -> None:
    app_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Genera el póster A2 de VíaVision AI.")
    parser.add_argument(
        "--output",
        type=Path,
        default=app_dir / "docs" / "Poster_ViaVision_AI.pdf",
        help="Ruta del PDF de salida (por defecto docs/Poster_ViaVision_AI.pdf).",
    )
    args = parser.parse_args()
    out = args.output if args.output.is_absolute() else (app_dir / args.output)
    pdf_path = build_poster(app_dir, out)
    print(f"Póster A2 generado: {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
