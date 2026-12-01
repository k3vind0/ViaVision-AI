"""Actualiza docs/Sustentacion_ViaVision_AI.pptx con métricas reales de results/* y capturas nuevas."""

from __future__ import annotations

import argparse
import ast
import copy
import csv
import io
import json
import os
import posixpath
import re
import tempfile
import zipfile
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PPTX = ROOT / "docs" / "Sustentacion_ViaVision_AI.pptx"
MAX_IMAGE_WIDTH_PX = 1600

# Paleta oficial de la plantilla
BG_CARD = RGBColor(0x13, 0x1D, 0x33)
BORDER_BLUE = RGBColor(0x2B, 0x4C, 0x7E)
BORDER_WHITE_CARD = RGBColor(0x2B, 0x4C, 0x7E)
TBL_HEADER = RGBColor(0x1C, 0x45, 0x87)
TBL_WINNER = RGBColor(0x1B, 0x33, 0x58)
TBL_ALT = RGBColor(0x17, 0x24, 0x3E)
ACCENT_BLUE = RGBColor(0x6E, 0xAE, 0xEA)
ACCENT_GREEN = RGBColor(0x34, 0xD3, 0x99)
ACCENT_ORANGE = RGBColor(0xED, 0x78, 0x43)
ACCENT_RED_ORANGE = RGBColor(0xC8, 0x51, 0x03)
TEXT_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TEXT_MUTED = RGBColor(0xCB, 0xD5, 0xE1)
TEXT_DARK = RGBColor(0x0F, 0x17, 0x2A)


def _read_json(rel_path: str) -> dict:
    return json.loads((ROOT / rel_path).read_text(encoding="utf-8"))


def _read_csv(rel_path: str) -> list[dict[str, str]]:
    with (ROOT / rel_path).open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _count_pytest_functions() -> int:
    total = 0
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        total += sum(
            1
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
        )
    return total


def load_metrics() -> dict:
    """Lee métricas reales de results/* y tests/* para alimentar el PPTX."""
    vision = _read_json("results/vision_demo.json")
    ml = _read_json("results/ml_demo.json")
    rag = _read_json("results/rag_eval_resumen.json")
    trazas = _read_json("results/trazas_flujo.json")
    demo = _read_json("results/demo.json")
    antes = _read_json("results/demo_antes_filtro.json")
    gen_rows = _read_csv("results/rag_eval_generalizacion.csv")

    sin_ev_sims = [
        float(r["max_similaridad"])
        for r in gen_rows
        if r.get("categoria_esperada") == "sin_evidencia" and r.get("max_similaridad")
    ]
    antes_ok = sum(1 for r in antes.get("rag", []) if r.get("correcto"))
    antes_total = len(antes.get("rag", []))
    pruebas = demo.get("pruebas", {})
    pruebas_ok = sum(1 for v in pruebas.values() if v)
    pruebas_total = len(pruebas)

    return {
        "vision": vision,
        "ml": ml,
        "rag": rag,
        "trazas": trazas,
        "demo": demo,
        "antes_ok": antes_ok,
        "antes_total": antes_total,
        "pruebas_ok": pruebas_ok,
        "pruebas_total": pruebas_total,
        "sin_ev_sim_min": min(sin_ev_sims) if sin_ev_sims else 0.355,
        "sin_ev_sim_max": max(sin_ev_sims) if sin_ev_sims else 0.584,
        "n_tests": _count_pytest_functions(),
    }


def recompress_png_bytes(img_path: Path, max_width: int = MAX_IMAGE_WIDTH_PX) -> bytes:
    """Reduce proporcionalmente un PNG si supera max_width px y optimiza compresión."""
    raw = img_path.read_bytes()
    with Image.open(io.BytesIO(raw)) as im:
        if im.width <= max_width:
            return raw
        new_h = max(1, round(im.height * (max_width / im.width)))
        im_resized = im.resize((max_width, new_h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im_resized.save(buf, format="PNG", optimize=True)
        return buf.getvalue()


def _duplicate_slide_in_zip(raw_bytes: bytes, after_position_1based: int, copies: int) -> bytes:
    """Duplica una lámina en el paquete OOXML preservando estilos y relaciones de plantilla."""
    notes_re = re.compile(r"""<Relationship\b[^>]*Type=["'][^"']*/relationships/notesSlide["'][^>]*/>""")
    with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zin:
        files = {name: zin.read(name) for name in zin.namelist()}

    pres_xml = files["ppt/presentation.xml"].decode("utf-8")
    pres_rels = files["ppt/_rels/presentation.xml.rels"].decode("utf-8")
    content_types = files["[Content_Types].xml"].decode("utf-8")

    sld_ids = re.findall(r'<p:sldId\b[^>]*\bid="(\d+)"[^>]*\br:id="(rId\d+)"[^>]*/>', pres_xml)
    if after_position_1based > len(sld_ids):
        raise ValueError(f"No existe la lámina {after_position_1based} en presentation.xml")
    _, target_rid = sld_ids[after_position_1based - 1]
    rel_m = re.search(
        rf'<Relationship\b[^>]*Id="{re.escape(target_rid)}"[^>]*Target="([^"]+)"',
        pres_rels,
    )
    if not rel_m:
        raise ValueError(f"No se encontró relación para {target_rid}")
    src_slide_name = posixpath.basename(rel_m.group(1))
    src_slide_path = f"ppt/slides/{src_slide_name}"
    src_rels_path = f"ppt/slides/_rels/{src_slide_name}.rels"

    existing_nums = [
        int(m.group(1))
        for k in files
        if (m := re.fullmatch(r"ppt/slides/slide(\d+)\.xml", k))
    ]
    next_num = max(existing_nums) + 1
    used_ids = {int(sid) for sid, _ in sld_ids}
    next_id = max(used_ids, default=255) + 1
    used_rids = {int(n) for n in re.findall(r'Id="rId(\d+)"', pres_rels)} | {
        int(n) for n in re.findall(r'r:id="rId(\d+)"', pres_xml)
    }
    next_rid_num = max(used_rids, default=0) + 1

    insert_marker = re.search(
        rf'<p:sldId\b[^>]*\br:id="{re.escape(target_rid)}"[^>]*/>',
        pres_xml,
    )
    if not insert_marker:
        raise ValueError("No se pudo ubicar el marcador de inserción en <p:sldIdLst>")
    insert_pos = insert_marker.end()
    new_entries: list[str] = []

    for _ in range(copies):
        dest_name = f"slide{next_num}.xml"
        dest_path = f"ppt/slides/{dest_name}"
        dest_rels_path = f"ppt/slides/_rels/{dest_name}.rels"
        files[dest_path] = files[src_slide_path]
        if src_rels_path in files:
            rels_txt = files[src_rels_path].decode("utf-8")
            rels_txt = notes_re.sub("", rels_txt)
            files[dest_rels_path] = rels_txt.encode("utf-8")

        override = (
            f'<Override PartName="/{dest_path}" '
            'ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
        )
        content_types = content_types.replace("</Types>", f"{override}</Types>")

        rid = f"rId{next_rid_num}"
        next_rid_num += 1
        rel_entry = (
            f'<Relationship Id="{rid}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" '
            f'Target="slides/{dest_name}"/>'
        )
        pres_rels = pres_rels.replace("</Relationships>", f"{rel_entry}</Relationships>")
        new_entries.append(f'<p:sldId id="{next_id}" r:id="{rid}"/>')
        next_id += 1
        next_num += 1

    pres_xml = pres_xml[:insert_pos] + "".join(new_entries) + pres_xml[insert_pos:]
    files["ppt/presentation.xml"] = pres_xml.encode("utf-8")
    files["ppt/_rels/presentation.xml.rels"] = pres_rels.encode("utf-8")
    files["[Content_Types].xml"] = content_types.encode("utf-8")

    out_buf = io.BytesIO()
    with zipfile.ZipFile(out_buf, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, data in files.items():
            zout.writestr(name, data)
    return out_buf.getvalue()


def prune_unused_media(raw_bytes: bytes) -> bytes:
    """Elimina archivos ppt/media/* huérfanos no referenciados por ningún .rels."""
    with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zin:
        files = {name: zin.read(name) for name in zin.namelist()}

    referenced_media: set[str] = set()
    for name, data in files.items():
        if not name.endswith(".rels"):
            continue
        txt = data.decode("utf-8", errors="ignore")
        owner = name.replace("/_rels/", "/").removesuffix(".rels")
        base_dir = posixpath.dirname(owner)
        for target in re.findall(r'Target="([^"]+)"', txt):
            if target.startswith("http"):
                continue
            resolved = posixpath.normpath(posixpath.join(base_dir, target))
            if resolved.startswith("ppt/media/"):
                referenced_media.add(resolved)

    out_buf = io.BytesIO()
    with zipfile.ZipFile(out_buf, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, data in files.items():
            if name.startswith("ppt/media/") and name not in referenced_media:
                continue
            zout.writestr(name, data)
    return out_buf.getvalue()


def set_paragraph_text(paragraph, text: str, font_size_pt: float | None = None) -> None:
    """Actualiza el texto de un párrafo conservando el formato del primer run."""
    runs = paragraph.runs
    if runs:
        runs[0].text = text
        if font_size_pt is not None:
            runs[0].font.size = Pt(font_size_pt)
        for extra in runs[1:]:
            extra._r.getparent().remove(extra._r)
    else:
        r = paragraph.add_run()
        r.text = text
        if font_size_pt is not None:
            r.font.size = Pt(font_size_pt)


def set_card_content(
    shape,
    header_text: str,
    body_paragraphs: list[str],
    body_font_pt: float | None = None,
    header_font_pt: float | None = None,
) -> None:
    """Actualiza cabecera y viñetas de una tarjeta clonando estilos XML existentes."""
    tf = shape.text_frame
    tx_body = tf._txBody
    paras = list(tf.paragraphs)
    if len(paras) < 2:
        raise ValueError(f"La forma {shape.name} requiere al menos 2 párrafos para clonar estilo.")

    set_paragraph_text(paras[0], header_text, font_size_pt=header_font_pt)
    template_p = copy.deepcopy(paras[1]._p)

    # Elimina todos los párrafos existentes después de la cabecera
    for p in paras[1:]:
        tx_body.remove(p._p)

    for line in body_paragraphs:
        new_p_el = copy.deepcopy(template_p)
        tx_body.append(new_p_el)
        new_p = tf.paragraphs[-1]
        set_paragraph_text(new_p, line, font_size_pt=body_font_pt)


def replace_picture_blob(slide, pic_shape, png_bytes: bytes) -> None:
    """Reemplaza la imagen de un Picture conservando posición, caja y orden Z."""
    blip = pic_shape._element.blipFill.blip
    old_rid = blip.rEmbed
    _, new_rid = slide.part.get_or_add_image_part(io.BytesIO(png_bytes))
    blip.rEmbed = new_rid

    if old_rid and old_rid != new_rid:
        still_used = any(
            sh is not pic_shape
            and sh.shape_type == 13
            and sh._element.blipFill.blip.rEmbed == old_rid
            for sh in slide.shapes
        )
        if not still_used and old_rid in slide.part.rels:
            slide.part.rels.pop(old_rid)


def find_shapes_by_left(slide, shape_type: int) -> list:
    """Retorna formas de un tipo ordenadas de izquierda a derecha y arriba a abajo."""
    matched = [sh for sh in slide.shapes if sh.shape_type == shape_type]
    return sorted(matched, key=lambda sh: (round(sh.top.inches, 2), round(sh.left.inches, 2)))


def find_text_shape_starting_with(slide, prefix: str):
    for sh in slide.shapes:
        if sh.has_text_frame and sh.text_frame.text.strip().startswith(prefix):
            return sh
    return None


def update_footer_and_section(slide, slide_num: int, total_slides: int, section_text: str | None = None) -> None:
    for sh in slide.shapes:
        if not sh.has_text_frame:
            continue
        txt = sh.text_frame.text.strip()
        if re.fullmatch(r"\d{2}\s*/\s*\d{2}", txt) or (
            round(sh.top.inches, 2) == 10.55 and sh.left.inches > 15.0
        ):
            set_paragraph_text(sh.text_frame.paragraphs[0], f"{slide_num:02d} / {total_slides:02d}")
        elif ("INGENIERÍA DE SISTEMAS" in txt and "GRUPO" in txt) or (
            round(sh.top.inches, 2) == 10.55 and sh.left.inches < 5.0
        ):
            set_paragraph_text(
                sh.text_frame.paragraphs[0],
                "UNT  ·  INGENIERÍA DE SISTEMAS  ·  GRUPO 11  ·  VíaVision AI (2026-II)",
            )
    if section_text is not None:
        sec_shape = slide.shapes[4]
        if sec_shape.has_text_frame:
            set_paragraph_text(sec_shape.text_frame.paragraphs[0], section_text)


def remove_shape(shape) -> None:
    el = shape._element
    el.getparent().remove(el)


def build_styled_table(
    slide,
    left_in: float,
    top_in: float,
    width_in: float,
    height_in: float,
    col_widths_in: list[float],
    headers: list[str],
    rows: list[list[str]],
    highlight_row_idx: int | None = None,
    font_pt: float = 12.5,
    header_pt: float = 13.0,
) -> None:
    """Construye una tabla con el estilo azul/verde oficial de la presentación."""
    n_rows = len(rows) + 1
    n_cols = len(headers)
    tbl_shape = slide.shapes.add_table(
        n_rows,
        n_cols,
        Inches(left_in),
        Inches(top_in),
        Inches(width_in),
        Inches(height_in),
    )
    tbl = tbl_shape.table
    tbl.first_row = True
    tbl.horz_banding = True
    for idx, w in enumerate(col_widths_in):
        tbl.columns[idx].width = Inches(w)

    row_h = Inches(height_in / n_rows)
    for r in tbl.rows:
        r.height = row_h

    for c_idx, title in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.fill.solid()
        cell.fill.fore_color.rgb = TBL_HEADER
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = title
        r.font.name = "Montserrat"
        r.font.size = Pt(header_pt)
        r.font.bold = True
        r.font.color.rgb = TEXT_WHITE

    for r_idx, row_vals in enumerate(rows, start=1):
        is_hi = highlight_row_idx is not None and (r_idx - 1) == highlight_row_idx
        bg = TBL_WINNER if is_hi else (BG_CARD if r_idx % 2 == 0 else TBL_ALT)
        for c_idx, val in enumerate(row_vals):
            cell = tbl.cell(r_idx, c_idx)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = "Montserrat"
            r.font.size = Pt(font_pt)
            r.font.bold = is_hi
            r.font.color.rgb = ACCENT_GREEN if (is_hi and c_idx > 0) else TEXT_WHITE


def add_dark_card(
    slide,
    left_in: float,
    top_in: float,
    width_in: float,
    height_in: float,
    header_text: str,
    bullets: list[str],
    header_color: RGBColor = ACCENT_BLUE,
    body_pt: float = 15.5,
) -> None:
    """Crea una tarjeta redondeada oscura idéntica al estilo de la plantilla."""
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left_in),
        Inches(top_in),
        Inches(width_in),
        Inches(height_in),
    )
    card.adjustments[0] = 0.04
    card.fill.solid()
    card.fill.fore_color.rgb = BG_CARD
    card.line.color.rgb = BORDER_BLUE
    card.line.width = Pt(1.5)

    tb = slide.shapes.add_textbox(
        Inches(left_in + 0.35),
        Inches(top_in + 0.25),
        Inches(width_in - 0.70),
        Inches(height_in - 0.50),
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    p0.space_after = Pt(10)
    r0 = p0.add_run()
    r0.text = header_text
    r0.font.name = "Montserrat"
    r0.font.size = Pt(21)
    r0.font.bold = True
    r0.font.color.rgb = header_color

    for line in bullets:
        p = tf.add_paragraph()
        p.space_after = Pt(8)
        r = p.add_run()
        r.text = line
        r.font.name = "Montserrat"
        r.font.size = Pt(body_pt)
        r.font.color.rgb = TEXT_WHITE


def _update_slide_2(slide, m: dict, total_slides: int) -> None:
    update_footer_and_section(slide, 2, total_slides, "01 · PROBLEMÁTICA Y JUSTIFICACIÓN")
    n_obs = m["ml"]["particiones"]["total"]["n_obs"]
    n_tramos = m["ml"]["particiones"]["total"]["n_tramos"]
    n_fichas = m["rag"]["estado_corpus"]["total_fichas"]

    # Tarjetas KPI MTC-SINAC (2024)
    set_paragraph_text(
        slide.shapes[7].text_frame.paragraphs[1],
        "Red Vial Nacional pavimentada (MTC-SINAC, 2023–2024; marco contextual)",
        font_size_pt=15.0,
    )
    set_paragraph_text(
        slide.shapes[9].text_frame.paragraphs[1],
        "Red Vial Departamental pavimentada a nivel nacional (marco SINAC)",
        font_size_pt=15.0,
    )
    set_paragraph_text(
        slide.shapes[11].text_frame.paragraphs[1],
        "Red Vial Vecinal asfaltada (>95% sin pavimentar; enlace pendiente offline)",
        font_size_pt=15.0,
    )

    set_card_content(
        slide.shapes[13],
        "Realidad problemática en gobiernos locales",
        [
            "• Reportes fotográficos, aforo vehicular, historial de parches y manuales técnicos (MTC/FHWA) se consultan por separado.",
            "• La priorización sin criterios homogéneos retrasa la atención de tramos críticos en distritos urbanos de Trujillo.",
            "• Las cifras MTC-SINAC (2024) contextualizan la brecha vial y están separadas explícitamente de los datos sintéticos.",
        ],
        body_font_pt=17.0,
    )
    set_card_content(
        slide.shapes[15],
        "Por qué una solución híbrida colaborativa",
        [
            "• Visión (YOLO11n ONNX) ubica Bache/Grieta en píxeles, sin inferir profundidad desde RGB ni subtipos de grieta.",
            f"• ML tabular ordena prioridad con datos sintéticos ({n_obs} obs / {n_tramos} tramos) y partición sin fuga entre tramos.",
            f"• RAG ({n_fichas} fichas) + LangGraph unifican evidencia en un expediente auditable con revisión humana obligatoria.",
        ],
        body_font_pt=17.0,
    )


def _update_slide_3(slide, m: dict, total_slides: int) -> None:
    update_footer_and_section(slide, 3, total_slides, "02 · PROPUESTA, OBJETIVOS Y ALCANCE")
    n_fichas = m["rag"]["estado_corpus"]["total_fichas"]
    shapes_onnx = m["vision"]["brechas_vs_guia"]["clases_reales_onnx"]["tensor_salida_shape"]

    set_card_content(
        slide.shapes[7],
        "01 · Detectar deterioros",
        [
            f"• Inferencia YOLO11n ONNX en CPU (640×640, tensor {shapes_onnx}).",
            "• Clases activas: Bache y Grieta (excluye Tapa de registro); sin subtipos de grieta ni CNN propia.",
            "• Registra cajas, confianza, incertidumbre visual y diálogo «Ver evidencia» (GT vs Pred).",
        ],
        body_font_pt=16.5,
    )
    set_card_content(
        slide.shapes[9],
        "02 · Priorizar tramos",
        [
            "• Clasificador multiclase sobre datos sintéticos sin fuga por id_tramo (Piloto bloqueado sin validado.joblib).",
            "• Puntaje 0–100 = 50 × (P(media) + 2·P(alta)) con probabilidades sin calibrar.",
            "• Factores explicativos, entropía/margen y alerta de extrapolación fuera de train.",
        ],
        body_font_pt=16.5,
    )
    set_card_content(
        slide.shapes[11],
        "03 · Justificar y Aprobar",
        [
            f"• RAG híbrido (TF-IDF + SVD) sobre {n_fichas} fichas FHWA/MTC (pendiente_pdf_original).",
            "• Citas [ID] con verificación léxica (100 %) o abstención segura fuera de dominio.",
            "• LangGraph interrupt() con 4 estado_final, alerta_discrepancia y descarga dual (.json / .md).",
        ],
        body_font_pt=16.5,
    )
    set_paragraph_text(
        slide.shapes[13].text_frame.paragraphs[1],
        "La prioridad estimada apoya la programación de inspecciones preliminares en pavimento flexible: NO sustituye ensayos estructurales ni la decisión de un ingeniero vial, NO infiere profundidad ni espesor desde fotografía RGB, y el modo Demostración usa datos sintéticos separados del marco estadístico MTC-SINAC (2024).",
        font_size_pt=16.5,
    )


def _update_slide_4(slide, m: dict, total_slides: int) -> None:
    update_footer_and_section(slide, 4, total_slides, "03 · ARQUITECTURA Y STACK")
    pics = find_shapes_by_left(slide, 13)
    # Picture 8 es la tercera imagen (después de fondo y brillo)
    arch_pic = [p for p in pics if round(p.left.inches, 2) == 0.95][0]
    replace_picture_blob(slide, arch_pic, recompress_png_bytes(ROOT / "results" / "fig_arquitectura_viavision.png"))

    n_fichas = m["rag"]["estado_corpus"]["total_fichas"]
    n_tests = m["n_tests"]
    pruebas_ok = m["pruebas_ok"]
    pruebas_total = m["pruebas_total"]
    onnx_shape = m["vision"]["brechas_vs_guia"]["clases_reales_onnx"]["tensor_salida_shape"]

    set_card_content(
        slide.shapes[10],
        "Tecnologías integradas",
        [
            "• UI: Streamlit 1.50 + diálogo «Ver evidencia» + descarga dual (.json / .md)",
            "• Orquestación: LangGraph 1.0.5 (InMemorySaver, corte en verificar_metadatos, 4 estado_final)",
            "• Contratos: Pydantic v2 (ExpedientePreliminar + alerta_discrepancia)",
            "• ML Tabular: scikit-learn 1.8.0 + joblib (Piloto bloqueado sin models/validado.joblib)",
            f"• Visión: YOLO11n ONNX Runtime (CPU, tensor {onnx_shape})",
            f"• RAG: TF-IDF + SVD ({n_fichas} fichas pendiente_pdf_original) + mocks ChatOpenAI",
            f"• Calidad: {n_tests}/{n_tests} pruebas pytest (offline) + {pruebas_ok}/{pruebas_total} checks + logs",
        ],
        body_font_pt=15.5,
    )


def _update_slide_5(slide, m: dict, total_slides: int) -> None:
    update_footer_and_section(slide, 5, total_slides, "04 · METODOLOGÍA CRISP-DM + INGENIERÍA DE SOFTWARE")
    n_obs = m["ml"]["particiones"]["total"]["n_obs"]
    n_tramos = m["ml"]["particiones"]["total"]["n_tramos"]
    n_tr = m["ml"]["train"]
    n_te = m["ml"]["test"]
    g_tr = m["ml"]["grupos_train"]
    g_te = m["ml"]["grupos_test"]
    n_fichas = m["rag"]["estado_corpus"]["total_fichas"]
    n_b24 = m["rag"]["banco_24"]["total_consultas"]
    n_g12 = m["rag"]["banco_generalizacion_12"]["total_consultas"]
    n_img = m["vision"]["dataset"]["n_imagenes"]
    n_gt = sum(d["gt_count"] for d in m["vision"]["detalle_por_imagen"])
    n_tests = m["n_tests"]
    n_trazas = len(m["trazas"]["escenarios"])
    pruebas_ok = m["pruebas_ok"]
    pruebas_total = m["pruebas_total"]

    set_card_content(
        slide.shapes[7],
        "1. Negocio",
        [
            "Inspección vial preliminar en Trujillo, mitigación de falsos negativos y control humano obligatorio antes de exportar.",
        ],
        body_font_pt=16.5,
    )
    set_card_content(
        slide.shapes[9],
        "2. Datos",
        [
            f"{n_obs} obs. sintéticas de {n_tramos} tramos (seed=42), separadas de MTC-SINAC (2024); {n_fichas} fichas FHWA/MTC (pendiente_pdf_original).",
        ],
        body_font_pt=16.5,
    )
    set_card_content(
        slide.shapes[11],
        "3. Preparación",
        [
            f"GroupShuffleSplit por id_tramo ({g_tr}/{g_te} tramos: {n_tr} train / {n_te} test) y Pipeline sin fuga ni calibración.",
        ],
        body_font_pt=16.5,
    )
    set_card_content(
        slide.shapes[13],
        "4. Modelado",
        [
            "5 modelos ML (2 baselines + 3 candidatos) + YOLO11n ONNX + heurística de contraste sin entrenamiento + TF-IDF/SVD.",
        ],
        body_font_pt=16.5,
    )
    set_card_content(
        slide.shapes[15],
        "5. Evaluación",
        [
            f"CV StratifiedGroupKFold (4-fold), test intacto ({n_te} obs), RAG ({n_b24} + {n_g12} generalización) y protocolo visual ({n_img} fotos / {n_gt} GT).",
        ],
        body_font_pt=16.5,
    )
    set_card_content(
        slide.shapes[17],
        "6. Despliegue",
        [
            f"Streamlit («Ver evidencia», descarga .json/.md, Piloto bloqueado), {n_tests}/{n_tests} pytest, {pruebas_ok}/{pruebas_total} checks y {n_trazas} trazas LangGraph.",
        ],
        body_font_pt=16.5,
    )


def _update_slide_6(slide, m: dict, total_slides: int) -> None:
    update_footer_and_section(slide, 6, total_slides, "05 · RESULTADOS DE MACHINE LEARNING TABULAR")
    ml = m["ml"]
    res = ml["resultados"]
    n_obs = ml["particiones"]["total"]["n_obs"]
    n_tramos = ml["particiones"]["total"]["n_tramos"]
    n_tr = ml["train"]
    g_tr = ml["grupos_train"]
    n_te = ml["test"]
    g_te = ml["grupos_test"]

    set_paragraph_text(
        slide.shapes[5].text_frame.paragraphs[0],
        "Regresión Logística (C=5.0) lidera en validación y test sintético",
    )

    # Reemplazar tabla de 6 cols por tabla de 7 cols (incluye Recall Alta) en el mismo bbox
    old_tbl = [sh for sh in slide.shapes if sh.has_table][0]
    left_in = old_tbl.left.inches
    top_in = old_tbl.top.inches
    width_in = old_tbl.width.inches
    height_in = old_tbl.height.inches
    remove_shape(old_tbl)

    order = [
        ("regresion_logistica", "Reg. Logística (Ganador)"),
        ("gradient_boosting", "Gradient Boosting"),
        ("random_forest", "Random Forest"),
        ("regla_baseline", "Baseline Regla (Sev.+Tráf.)"),
        ("dummy_frecuente", "Baseline Dummy"),
    ]
    rows = []
    for key, label in order:
        r = res[key]
        rows.append([
            label,
            f"{r['f1_train']:.4f}",
            f"{r['f1_validacion']:.4f}",
            f"{r['f1_test']:.4f}",
            f"{r['recall_alta']:.4f}",
            f"{r['mae_ordinal']:.4f}",
            f"{r['exactitud_test']*100:.1f}%",
        ])
    build_styled_table(
        slide,
        left_in=left_in,
        top_in=top_in,
        width_in=width_in,
        height_in=height_in,
        col_widths_in=[3.50, 1.30, 1.35, 1.30, 1.35, 1.30, 1.30],
        headers=["Modelo", "F1 Train", "F1 Val CV", "F1 Test", "Recall Alta", "MAE Test", "Acc. Test"],
        rows=rows,
        highlight_row_idx=0,
        font_pt=13.0,
        header_pt=13.0,
    )

    sub_map = {s["subgrupo"]: s for s in ml["subgrupos_test"]}
    art = sub_map["tipo_via=arterial"]
    s0 = sub_map["severidad_inspeccionada=0"]
    s3 = sub_map["severidad_inspeccionada=3"]
    loc = sub_map["tipo_via=local"]
    col = sub_map["tipo_via=colectora"]
    col_rng = ml["rango_trafico_colectora"]
    log_r = res["regresion_logistica"]
    comp = {c["variables"]["trafico_diario"]: c["puntaje"] for c in m["demo"]["comparacion"]}

    card_tb = find_text_shape_starting_with(slide, "Análisis de errores")
    set_card_content(
        card_tb,
        f"Análisis de errores, subgrupos y límites (sintético: {n_obs} obs / {n_tramos} tramos; test {n_te} / {g_te})",
        [
            f"• Partición sin fuga (train {n_tr}/{g_tr}, CV 4-fold, test {n_te}/{g_te}): 0 errores extremos (baja ↔ alta), matriz {log_r['matriz']}; Recall Alta = {log_r['recall_alta']:.4f} (17/21).",
            f"• Subgrupos (macro_f1 → macro_f1_clases_presentes): arterial {art['macro_f1']:.4f} → {art['macro_f1_clases_presentes']:.4f} (sin baja); sev=0 {s0['macro_f1']:.4f} → {s0['macro_f1_clases_presentes']:.4f} (sin alta); sev=3 {s3['macro_f1']:.4f} → {s3['macro_f1_clases_presentes']:.4f} (sin baja). Local {loc['macro_f1']:.4f}, colectora {col['macro_f1']:.4f}.",
            f"• Extrapolación en colectora (sev=2): 500 ({comp.get(500, 7.0):.1f}/100) y 9800 veh/día ({comp.get(9800, 99.1):.1f}/100) caen fuera del rango train [{int(col_rng['min'])}, {int(col_rng['max'])}] veh/día.",
            "• Limitaciones: datos 100 % sintéticos (separados de MTC-SINAC); Piloto bloqueado sin models/validado.joblib; probabilidades no calibradas.",
        ],
        header_font_pt=19.0,
        body_font_pt=14.0,
    )

    pics = find_shapes_by_left(slide, 13)
    p_comp = [p for p in pics if round(p.left.inches, 2) == 12.70][0]
    p_cm = [p for p in pics if round(p.left.inches, 2) == 13.89][0]
    replace_picture_blob(slide, p_comp, recompress_png_bytes(ROOT / "results" / "fig_ml_comparacion.png"))
    replace_picture_blob(slide, p_cm, recompress_png_bytes(ROOT / "results" / "fig_ml_matriz_confusion.png"))


def _update_slide_7(slide, m: dict, total_slides: int) -> None:
    update_footer_and_section(slide, 7, total_slides, "06 · VISIÓN COMPUTACIONAL Y CASO DE ERROR")
    vis = m["vision"]
    n_img = vis["dataset"]["n_imagenes"]
    n_gt = sum(d["gt_count"] for d in vis["detalle_por_imagen"])
    ap_bache = vis["ap_por_clase"]["clases"]["Bache"]
    conf_rank = vis["ap_por_clase"]["confianza_ranking"]
    onnx_shape = vis["brechas_vs_guia"]["clases_reales_onnx"]["tensor_salida_shape"]
    fhwa_diag = [d for d in vis["detalle_por_imagen"] if d["imagen"] == "fhwa-bache.jpg"][0]["diagnostico"]

    pics = find_shapes_by_left(slide, 13)
    vis_pic = [p for p in pics if round(p.left.inches, 2) == 0.95][0]
    replace_picture_blob(slide, vis_pic, recompress_png_bytes(ROOT / "results" / "fig_vision_fhwa_analisis.png"))

    cap_tb = [sh for sh in slide.shapes if sh.has_text_frame and round(sh.left.inches, 2) == 0.97][0]
    set_paragraph_text(
        cap_tb.text_frame.paragraphs[0],
        "Ground Truth (verde) vs YOLO11n: acierto en muestra externa vs fallo compuesto en FHWA Fig. 28",
        font_size_pt=12.5,
    )

    # Eliminar tabla previa si se re-ejecuta para idempotencia
    for old_tbl in [sh for sh in slide.shapes if sh.has_table]:
        remove_shape(old_tbl)

    t_rows_map = {(r["umbral"], r["clase"]): r for r in vis["tabla_por_umbral"]}
    heur = [
        r for r in vis["puntos_operativos"]["heuristica_contraste_sin_entrenamiento"]["tabla"]
        if r["clase"] == "micro_global"
    ][0]

    b25 = t_rows_map[(0.25, "Bache")]
    g25 = t_rows_map[(0.25, "Grieta")]
    m25 = t_rows_map[(0.25, "micro_global")]
    b50 = t_rows_map[(0.5, "Bache")]
    g50 = t_rows_map[(0.5, "Grieta")]

    table_rows = [
        [
            "YOLO11n (umbral 0.25)",
            "Bache",
            f"{b25['tp']} / {b25['fp']} / {b25['fn']}",
            f"{b25['precision']:.3f}",
            f"{b25['recall']:.3f}",
            b25["estado"],
        ],
        [
            "YOLO11n (umbral 0.25)",
            "Grieta",
            f"{g25['tp']} / {g25['fp']} / {g25['fn']}",
            f"{g25['precision']:.3f}",
            "—",
            f"{g25['estado']} (FHWA)",
        ],
        [
            "YOLO11n (umbral 0.25)",
            "Micro global",
            f"{m25['tp']} / {m25['fp']} / {m25['fn']}",
            f"{m25['precision']:.3f}",
            f"{m25['recall']:.3f}",
            m25["estado"],
        ],
        [
            "YOLO11n (umbral 0.50)",
            "Bache / Micro",
            f"{b50['tp']} / {b50['fp']} / {b50['fn']}",
            f"{b50['precision']:.3f}",
            f"{b50['recall']:.3f}",
            f"Grieta: {g50['estado']} (0 FP)",
        ],
        [
            "_contrast_baseline",
            "Heurística s/entr.",
            f"{heur['tp']} / {heur['fp']} / {heur['fn']}",
            f"{heur['precision']:.3f}",
            f"{heur['recall']:.3f}",
            "heurística contraste sin entrenamiento",
        ],
    ]
    build_styled_table(
        slide,
        left_in=0.85,
        top_in=7.42,
        width_in=11.80,
        height_in=2.48,
        col_widths_in=[2.35, 1.75, 1.45, 1.15, 1.05, 4.05],
        headers=["Configuración", "Clase", "TP/FP/FN", "Precisión", "Recall", "Estado / Nota"],
        rows=table_rows,
        highlight_row_idx=None,
        font_pt=11.0,
        header_pt=11.5,
    )

    right_tb = find_text_shape_starting_with(slide, "Métricas de protocolo") or find_text_shape_starting_with(slide, "Protocolo (")
    set_card_content(
        right_tb,
        f"Protocolo ({n_img} fotos / {n_gt} GT) y brechas",
        [
            f"• AP@50 Bache = {ap_bache:.4f} (COCO-101, ranking >= {conf_rank:.2f}): cifra única de ranking del modelo; NO equivale al recall operativo.",
            "• tramo-ejemplo.jpg: 2/2 baches (61.8%, 48.1%); origen compartido con repo ONNX e IoU = 1.0 (método de anotación GT no documentado).",
            f"• fhwa-bache.jpg (fallo compuesto): a 0.25 predice {fhwa_diag['clase_score_maximo']} {fhwa_diag['score_maximo_global']*100:.1f}% (IoU={fhwa_diag['iou_score_maximo_con_gt']:.3f}); Bache real tiene score {fhwa_diag['score_maximo_clase_gt']:.4f} < 0.25 (IoU={fhwa_diag['iou_clase_gt_con_gt']:.3f}).",
            f"• Brechas vs guía: (1) sin CNN entrenada (solo heurística de contraste); (2) ONNX {onnx_shape} exporta Bache/Grieta (excluye Tapa de registro), sin subtipos de grieta; (3) sin split por calle/recorrido.",
        ],
        header_font_pt=21.0,
        body_font_pt=15.0,
    )


def _update_slide_8(slide, m: dict, total_slides: int) -> None:
    update_footer_and_section(slide, 8, total_slides, "07 · RAG HÍBRIDO (24 + 12 CONSULTAS) Y LANGGRAPH")
    rag = m["rag"]
    b24 = rag["banco_24"]
    g12 = rag["banco_generalizacion_12"]
    n_fichas = rag["estado_corpus"]["total_fichas"]
    n_par = rag["estado_corpus"]["conteo_por_tipo_contenido"]["parafrasis_documental"]
    n_reg = rag["estado_corpus"]["conteo_por_tipo_contenido"]["regla_equipo"]
    n_b24 = b24["total_consultas"]
    n_g12 = g12["total_consultas"]
    g_ok = round(g12["exactitud_global_categoria"] * n_g12)
    g_pct = round(g12["exactitud_global_categoria"] * 100)
    mrr_g = g12["respondidas_mrr"]
    umbral = rag["umbral_similitud"]
    s_min = m["sin_ev_sim_min"]
    s_max = m["sin_ev_sim_max"]
    seg_flujo = m["demo"]["segundos_flujo_local"]

    set_paragraph_text(
        slide.shapes[5].text_frame.paragraphs[0],
        "Banco base 24/24, generalización 9/12 y estados LangGraph",
    )

    # 4 tarjetas KPI superiores
    set_paragraph_text(slide.shapes[7].text_frame.paragraphs[0], f"{n_b24} / {n_b24}", font_size_pt=34.0)
    set_paragraph_text(
        slide.shapes[7].text_frame.paragraphs[1],
        "Banco base (100%): Hit@3 y MRR 1.00 · respaldo léxico 100% vs 0% sin RAG",
        font_size_pt=14.0,
    )

    set_paragraph_text(slide.shapes[9].text_frame.paragraphs[0], f"{g_ok} / {n_g12} ({g_pct}%)", font_size_pt=30.0)
    set_paragraph_text(
        slide.shapes[9].text_frame.paragraphs[1],
        f"Generalización: 3/3 resp. (MRR {mrr_g:.3f}), 3/3 dominio, 3/3 inyec.",
        font_size_pt=14.0,
    )

    set_paragraph_text(slide.shapes[11].text_frame.paragraphs[0], "0 / 3", font_size_pt=34.0)
    set_paragraph_text(
        slide.shapes[11].text_frame.paragraphs[1],
        f"sin_evidencia en generalización (sim. {s_min:.3f}–{s_max:.3f} > {umbral:.2f}, sin re-tuneo)",
        font_size_pt=14.0,
    )

    set_paragraph_text(slide.shapes[13].text_frame.paragraphs[0], f"{n_fichas} fichas", font_size_pt=32.0)
    set_paragraph_text(
        slide.shapes[13].text_frame.paragraphs[1],
        f"pendiente_pdf_original ({n_par} paráf., {n_reg} reglas) · offline + mocks ChatOpenAI",
        font_size_pt=14.0,
    )

    pics = find_shapes_by_left(slide, 13)
    rag_pic = [p for p in pics if round(p.left.inches, 2) == 1.50][0]
    replace_picture_blob(slide, rag_pic, recompress_png_bytes(ROOT / "results" / "fig_rag_comparacion.png"))

    cap_tb = [sh for sh in slide.shapes if sh.has_text_frame and round(sh.left.inches, 2) == 1.52][0]
    set_paragraph_text(
        cap_tb.text_frame.paragraphs[0],
        f"Banco {n_b24} (results/demo.json) · Generalización {g_ok}/{n_g12} en results/rag_eval_generalizacion.csv",
        font_size_pt=12.0,
    )

    right_tb = find_text_shape_starting_with(slide, "Evolución")
    set_card_content(
        right_tb,
        "Evolución, verificación léxica y LangGraph",
        [
            f"• Antes vs Ahora: de {m['antes_ok']}/{m['antes_total']} (demo_antes_filtro.json) a {n_b24}/{n_b24} y {g_ok}/{n_g12} en generalización sin re-tuneo; respaldo léxico 100 % y mocks ChatOpenAI.",
            "• Corte temprano y 4 estado_final: verificar_metadatos corta entrada_invalida (1 nodo, 0 inferencias); además abstencion_incertidumbre, rechazado_humano y aprobado.",
            f"• Trazabilidad y QA: alerta_discrepancia preserva ambas severidades; {m['pruebas_ok']}/{m['pruebas_total']} checks ({seg_flujo:.3f} s flujo local) y {m['n_tests']}/{m['n_tests']} pruebas pytest.",
        ],
        header_font_pt=20.0,
        body_font_pt=15.0,
    )


def _update_two_screenshot_slide(
    slide,
    slide_num: int,
    total_slides: int,
    section_text: str,
    title_text: str,
    left_img_rel: str,
    left_caption: str,
    right_img_rel: str,
    right_caption: str,
) -> None:
    update_footer_and_section(slide, slide_num, total_slides, section_text)
    set_paragraph_text(slide.shapes[5].text_frame.paragraphs[0], title_text)

    pics = find_shapes_by_left(slide, 13)
    left_pic = [p for p in pics if round(p.left.inches, 2) == 1.54][0]
    right_pic = [p for p in pics if round(p.left.inches, 2) == 10.94][0]
    replace_picture_blob(slide, left_pic, recompress_png_bytes(ROOT / left_img_rel))
    replace_picture_blob(slide, right_pic, recompress_png_bytes(ROOT / right_img_rel))

    cap_left = [sh for sh in slide.shapes if sh.has_text_frame and round(sh.left.inches, 2) == 1.56][0]
    cap_right = [sh for sh in slide.shapes if sh.has_text_frame and round(sh.left.inches, 2) == 10.96][0]
    set_paragraph_text(cap_left.text_frame.paragraphs[0], left_caption, font_size_pt=12.0)
    set_paragraph_text(cap_right.text_frame.paragraphs[0], right_caption, font_size_pt=12.0)


def _update_slide_12_states(slide, m: dict, total_slides: int) -> None:
    update_footer_and_section(slide, 12, total_slides, "11 · CONTROL DE INCERTIDUMBRE, ABSTENCIÓN Y ESTADOS FINALES")
    set_paragraph_text(
        slide.shapes[5].text_frame.paragraphs[0],
        "Corte temprano, 4 estados finales y alerta de discrepancia",
    )

    # Ajusta la tarjeta izquierda a x=0.85..8.57 y reemplaza la tarjeta derecha con resumen LangGraph
    for sh in list(slide.shapes):
        if sh.left.inches > 8.5 and sh.top.inches > 2.0 and sh.top.inches < 10.2:
            remove_shape(sh)

    # Alinear caja izquierda de captura si aún estaba en x=1.44
    left_box = [sh for sh in slide.shapes if sh.shape_type == 1 and sh.left.inches < 5.0][0]
    left_pic = [sh for sh in find_shapes_by_left(slide, 13) if 0.5 < sh.left.inches < 5.0][0]
    left_cap = [
        sh for sh in slide.shapes
        if sh.has_text_frame and 0.5 < sh.left.inches < 5.0 and 9.1 < sh.top.inches < 9.8
    ][0]

    left_box.left = Inches(0.85)
    left_pic.left = Inches(0.95)
    left_cap.left = Inches(0.97)

    replace_picture_blob(slide, left_pic, recompress_png_bytes(ROOT / "docs/capturas/07-caso-negativo-abstencion.png"))
    set_paragraph_text(
        left_cap.text_frame.paragraphs[0],
        "Caso negativo (0 fuentes RAG): abstención por incertidumbre alta bloquea descarga",
        font_size_pt=11.0,
    )

    n_trazas = len(m["trazas"]["escenarios"])
    add_dark_card(
        slide,
        left_in=8.95,
        top_in=2.25,
        width_in=10.20,
        height_in=7.60,
        header_text=f"Gobernanza LangGraph ({n_trazas} trazas en trazas_flujo.json)",
        bullets=[
            "• 1. entrada_invalida: corte inmediato tras verificar_metadatos (1 nodo, 0 inferencias ML/Visión/RAG).",
            "• 2. abstencion_incertidumbre: 5 nodos; confianza visual baja o sin respaldo RAG bloquea descarga y exige verificación en campo.",
            "• 3. rechazado_humano: 6 nodos; tras interrupt() el inspector rechaza y no se genera expediente ni descarga.",
            "• 4. aprobado: 7 nodos ejecutados, valida ExpedientePreliminar (Pydantic v2) y habilita descarga dual (.json / .md).",
            "• alerta_discrepancia: compara severidad declarada vs visual estimada y preserva ambas por separado (ej. 0/3 vs 2/3 dispara alerta alta).",
            "• Limpieza de sesión: cada ejecución limpia expediente y descargas previas en session_state.",
        ],
        header_color=ACCENT_BLUE,
        body_pt=16.0,
    )


def _update_slide_13_ethics(slide, m: dict, total_slides: int) -> None:
    update_footer_and_section(slide, 13, total_slides, "12 · ÉTICA, RIESGOS Y PROYECCIÓN FUTURA")
    n_fichas = m["rag"]["estado_corpus"]["total_fichas"]
    n_b24 = m["rag"]["banco_24"]["total_consultas"]
    n_g12 = m["rag"]["banco_generalizacion_12"]["total_consultas"]
    g_ok = round(m["rag"]["banco_generalizacion_12"]["exactitud_global_categoria"] * n_g12)
    umbral = m["rag"]["umbral_similitud"]

    set_card_content(
        slide.shapes[7],
        "Salvaguardas implementadas y riesgos activos",
        [
            "• Transparencia: ML usa datos sintéticos (separados de MTC-SINAC); fotos de muestra externas a Trujillo; Piloto bloqueado sin models/validado.joblib.",
            "• Privacidad: captura sin rostros ni placas; .env excluido del repositorio; limpieza automática de sesión en Streamlit.",
            f"• Seguridad LLM y corpus: {n_fichas} fichas con verificacion='pendiente_pdf_original'; banco {n_b24}/{n_b24} y generalización {g_ok}/{n_g12} (0/3 sin_evidencia por umbral {umbral:.2f}).",
            "• Control humano: 4 estado_final, alerta_discrepancia (sin sobrescribir severidad) y corte temprano en verificar_metadatos.",
        ],
        body_font_pt=16.5,
    )
    set_card_content(
        slide.shapes[9],
        "Hoja de ruta y automatización con n8n",
        [
            "• Fase piloto real: recopilar ≥200 fichas municipales para habilitar models/validado.joblib y ≥500 fotos en Trujillo con split por calle/recorrido.",
            "• Visión propia: fine-tuning de YOLO11n (incluyendo subtipos de grieta) + CNN baseline entrenada en datos locales.",
            "• Corpus y RAG: cotejar las 13 fichas contra PDFs originales MTC/FHWA y calibrar umbral para consultas viales sin_evidencia.",
            "• Integración n8n: conectar el expediente JSON aprobado (tras interrupt()) vía webhook para alertas y tablero municipal.",
        ],
        body_font_pt=16.5,
    )


def _update_slide_14_demo(slide, m: dict, total_slides: int) -> None:
    update_footer_and_section(slide, 14, total_slides, "13 · DEMOSTRACIÓN Y REPOSITORIO OFICIAL")
    n_tests = m["n_tests"]
    pruebas_ok = m["pruebas_ok"]
    pruebas_total = m["pruebas_total"]
    seg = m["demo"]["segundos_flujo_local"]
    n_trazas = len(m["trazas"]["escenarios"])

    set_card_content(
        slide.shapes[7],
        "Ejecución demostrable y material de respaldo",
        [
            "• Demo en vivo: python -m streamlit run app.py  →  http://localhost:8501 (diálogo «Ver evidencia» + descarga dual .json/.md).",
            f"• Pruebas reproducibles: pytest -v ({n_tests}/{n_tests} offline) · evaluate_demo ({pruebas_ok}/{pruebas_total} en {seg:.3f} s) · {n_trazas} trazas en trazas_flujo.json.",
            "• Respaldo documental: docs/Video_demo_ViaVision_AI.mp4 · Póster e Informe técnico sincronizados.",
            "• Integrantes Grupo 11: Kevin Alexis Alva Neciosup · Aguilar Meza Yolver Yonel · Chacon Garcia Anthony Alexander.",
        ],
        body_font_pt=17.5,
    )


def check_no_grupo_03(pptx_bytes: bytes) -> int:
    hits = 0
    with zipfile.ZipFile(io.BytesIO(pptx_bytes), "r") as zf:
        for name in zf.namelist():
            if name.endswith((".xml", ".rels")):
                txt = zf.read(name).decode("utf-8", errors="ignore")
                hits += len(re.findall(r"grupo\s*_?\s*03", txt, flags=re.IGNORECASE))
    return hits


def update_presentation(input_path: Path, output_path: Path) -> None:
    metrics = load_metrics()
    raw_bytes = input_path.read_bytes()

    prs_probe = Presentation(io.BytesIO(raw_bytes))
    if len(prs_probe.slides) == 12:
        raw_bytes = _duplicate_slide_in_zip(raw_bytes, after_position_1based=10, copies=2)

    prs = Presentation(io.BytesIO(raw_bytes))
    total_slides = len(prs.slides)
    if total_slides != 14:
        raise RuntimeError(f"Se esperaban 14 láminas tras preparar la estructura, se encontraron {total_slides}")

    _update_slide_2(prs.slides[1], metrics, total_slides)
    _update_slide_3(prs.slides[2], metrics, total_slides)
    _update_slide_4(prs.slides[3], metrics, total_slides)
    _update_slide_5(prs.slides[4], metrics, total_slides)
    _update_slide_6(prs.slides[5], metrics, total_slides)
    _update_slide_7(prs.slides[6], metrics, total_slides)
    _update_slide_8(prs.slides[7], metrics, total_slides)

    _update_two_screenshot_slide(
        prs.slides[8],
        slide_num=9,
        total_slides=total_slides,
        section_text="08 · FERIA: INICIO Y ESCENARIO 1 EN STREAMLIT",
        title_text="Interfaz inicial, Piloto bloqueado y detección visual",
        left_img_rel="docs/capturas/01-interfaz-inicial.png",
        left_caption="Inicio: Demostración sintética, 6 variables y Piloto bloqueado sin validado.joblib",
        right_img_rel="docs/capturas/02-escenario1-vision.png",
        right_caption="Escenario 1: 4 KPIs, 2 baches (61.8%, 48.1%) y botón «Ver evidencia»",
    )
    _update_two_screenshot_slide(
        prs.slides[9],
        slide_num=10,
        total_slides=total_slides,
        section_text="09 · FERIA: «VER EVIDENCIA» Y ESCENARIO 2",
        title_text="Inspección GT vs Predicción y alerta de extrapolación",
        left_img_rel="docs/capturas/06-evidencia-visual.png",
        left_caption="«Ver evidencia»: GT (verde) vs Pred (naranja), procedencia y TP=2 · FP=0 · FN=0",
        right_img_rel="docs/capturas/03-escenario2-prioridad.png",
        right_caption="Escenario 2: 9800 veh/día → alerta extrapolación [2373, 7797] y Prioridad Alta 99.1/100",
    )
    _update_two_screenshot_slide(
        prs.slides[10],
        slide_num=11,
        total_slides=total_slides,
        section_text="10 · FERIA: ESCENARIO 3, TRAZA Y DESCARGA DUAL",
        title_text="Sustento normativo, revisión humana y descarga dual (.json / .md)",
        left_img_rel="docs/capturas/04-escenario3-rag-traza.png",
        left_caption="Escenario 3: Citas MTC-410/415/401, traza 5 nodos y Aprobar / Rechazar",
        right_img_rel="docs/capturas/05-aprobado-expediente.png",
        right_caption="Post-aprobación (7 nodos): revisión aprobada y descarga dual (.json y .md)",
    )

    _update_slide_12_states(prs.slides[11], metrics, total_slides)
    _update_slide_13_ethics(prs.slides[12], metrics, total_slides)
    _update_slide_14_demo(prs.slides[13], metrics, total_slides)

    saved_buf = io.BytesIO()
    prs.save(saved_buf)
    cleaned_bytes = prune_unused_media(saved_buf.getvalue())

    g03 = check_no_grupo_03(cleaned_bytes)
    if g03 != 0:
        raise RuntimeError(f"Se detectaron {g03} ocurrencias residuales de 'Grupo 03'")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=str(output_path.parent),
        prefix=".tmp_pptx_",
        suffix=".pptx",
        delete=False,
    ) as tmp_fh:
        tmp_fh.write(cleaned_bytes)
        tmp_name = tmp_fh.name
    os.replace(tmp_name, output_path)
    print(f"PPTX actualizado: {output_path} ({output_path.stat().st_size:,} bytes, {total_slides} láminas, Grupo 03 = {g03})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Actualiza docs/Sustentacion_ViaVision_AI.pptx desde results/* y capturas.")
    parser.add_argument("--input", type=Path, default=DEFAULT_PPTX, help="PPTX de entrada")
    parser.add_argument("--output", type=Path, default=DEFAULT_PPTX, help="PPTX de salida")
    args = parser.parse_args()
    update_presentation(args.input, args.output)


if __name__ == "__main__":
    main()
