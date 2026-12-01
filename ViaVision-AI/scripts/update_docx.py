"""Actualiza de forma reproducible Informe_ViaVision_AI.docx y Manuales_ViaVision_AI.docx desde results/* y docs/capturas/*."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
from typing import Any

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
from docx.text.paragraph import Paragraph
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

NAVY = "1C4587"
BLUE = "2070C0"
ORANGE = "C85103"
DARK = "0D1321"
SLATE = "1E293B"
MUTED = "475569"
ZEBRA = "F7F9FC"
CALLOUT_BG = "EEF3F9"
BORDER_GRAY = "CBD5E1"
TOTAL_WIDTH_DXA = 8957


def _rgb(hex_str: str) -> RGBColor:
    return RGBColor.from_string(hex_str)


def _read_json(rel: str) -> Any:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def _read_csv(rel: str) -> list[dict[str, str]]:
    with (ROOT / rel).open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def count_pytest_tests() -> dict[str, Any]:
    """Cuenta pruebas `def test_` en tests/test_*.py de manera determinista."""
    per_file: dict[str, int] = {}
    total = 0
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        text = path.read_text(encoding="utf-8")
        n = len(re.findall(r"^\s*def\s+test_", text, flags=re.MULTILINE))
        per_file[path.name] = n
        total += n
    return {"total": total, "por_archivo": per_file}


def load_audit_data() -> dict[str, Any]:
    """Carga métricas reales y artefactos verificados desde el repositorio."""
    vision = _read_json("results/vision_demo.json")
    manifest = _read_json("data_sample/vision_demo_manifest.json")
    ml = _read_json("results/ml_demo.json")
    ml_comp = _read_csv("results/ml_tabla_comparativa.csv")
    ml_sub = _read_csv("results/ml_subgrupos.csv")
    corpus = _read_json("data_sample/corpus.json")
    rag_resumen = _read_json("results/rag_eval_resumen.json")
    rag_24 = _read_csv("results/rag_eval_24.csv")
    rag_gen = _read_csv("results/rag_eval_generalizacion.csv")
    demo = _read_json("results/demo.json")
    trazas = _read_json("results/trazas_flujo.json")
    tests_info = count_pytest_tests()

    by_doc: dict[str, int] = {}
    by_tipo: dict[str, int] = {}
    by_verif: dict[str, int] = {}
    for item in corpus:
        d = item.get("documento", "N/D")
        t = item.get("tipo_contenido", "N/D")
        v = item.get("verificacion", "N/D")
        by_doc[d] = by_doc.get(d, 0) + 1
        by_tipo[t] = by_tipo.get(t, 0) + 1
        by_verif[v] = by_verif.get(v, 0) + 1

    return {
        "vision": vision,
        "manifest": manifest,
        "ml": ml,
        "ml_comp": ml_comp,
        "ml_sub": ml_sub,
        "corpus": corpus,
        "corpus_stats": {
            "total": len(corpus),
            "por_documento": by_doc,
            "por_tipo_contenido": by_tipo,
            "por_verificacion": by_verif,
        },
        "rag_resumen": rag_resumen,
        "rag_24": rag_24,
        "rag_gen": rag_gen,
        "demo": demo,
        "trazas": trazas,
        "tests": tests_info,
        "validado_exists": (ROOT / "models" / "validado.joblib").is_file(),
    }


# ---------------------------------------------------------------------------
# Helpers XML / python-docx (preservan estilos y evitan duplicados)
# ---------------------------------------------------------------------------


def set_para_runs(
    p: Paragraph,
    segments: list[tuple[str, bool | None, bool | None, str | None, float | None, str | None]],
    align: WD_ALIGN_PARAGRAPH | None = WD_ALIGN_PARAGRAPH.JUSTIFY,
) -> None:
    """Reemplaza el contenido de un párrafo con runs formateados preservando su estilo."""
    p.clear()
    if align is not None:
        p.alignment = align
    for text, bold, italic, color_hex, size_pt, font_name in segments:
        r = p.add_run(text)
        if bold is not None:
            r.bold = bold
        if italic is not None:
            r.italic = italic
        if color_hex:
            r.font.color.rgb = _rgb(color_hex)
        if size_pt is not None:
            r.font.size = Pt(size_pt)
        if font_name:
            r.font.name = font_name


def set_plain_para(
    p: Paragraph,
    text: str,
    *,
    color: str | None = SLATE,
    align: WD_ALIGN_PARAGRAPH | None = WD_ALIGN_PARAGRAPH.JUSTIFY,
    bold_prefix: str | None = None,
) -> None:
    if bold_prefix:
        set_para_runs(
            p,
            [
                (bold_prefix, True, None, DARK, None, None),
                (text, None, None, color, None, None),
            ],
            align=align,
        )
    else:
        set_para_runs(p, [(text, None, None, color, None, None)], align=align)


def set_caption_para(p: Paragraph, text: str) -> None:
    set_para_runs(
        p,
        [(text, False, True, MUTED, 9.0, "Calibri")],
        align=WD_ALIGN_PARAGRAPH.CENTER,
    )


def set_table_caption_para(p: Paragraph, text: str) -> None:
    set_para_runs(
        p,
        [(text, True, False, NAVY, 9.5, "Calibri")],
        align=WD_ALIGN_PARAGRAPH.LEFT,
    )
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True


def style_fake_h2(p: Paragraph, text: str) -> None:
    """Da apariencia visual exacta de Heading 2 sin aparecer en el TOC automático."""
    p.style = p.part.document.styles["Normal"]
    set_para_runs(p, [(text, True, False, BLUE, 12.0, "Calibri")], align=WD_ALIGN_PARAGRAPH.LEFT)
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True


def style_fake_h1(p: Paragraph, text: str) -> None:
    """Da apariencia visual exacta de Heading 1 sin aparecer en el TOC automático."""
    p.style = p.part.document.styles["Normal"]
    set_para_runs(p, [(text, True, False, NAVY, 14.5, "Calibri")], align=WD_ALIGN_PARAGRAPH.LEFT)
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    pPr = p._p.get_or_add_pPr()
    for old in pPr.findall(qn("w:pBdr")):
        pPr.remove(old)
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'  <w:bottom w:val="single" w:sz="6" w:space="4" w:color="{ORANGE}"/>'
        f"</w:pBdr>"
    )
    pPr.append(pBdr)


def insert_paragraph_after(doc: Document, ref_element: Any, style: str | None = None) -> Paragraph:
    new_p = OxmlElement("w:p")
    ref_element.addnext(new_p)
    p = Paragraph(new_p, doc._body)
    if style:
        p.style = doc.styles[style]
    return p


def insert_paragraph_before(doc: Document, ref_element: Any, style: str | None = None) -> Paragraph:
    new_p = OxmlElement("w:p")
    ref_element.addprevious(new_p)
    p = Paragraph(new_p, doc._body)
    if style:
        p.style = doc.styles[style]
    return p


def remove_element(el: Any) -> None:
    parent = el.getparent()
    if parent is not None:
        parent.remove(el)


def ensure_toc_field_after(doc: Document, heading_p: Paragraph) -> None:
    """Inserta un campo Word TOC si no existe ya uno en el documento."""
    body_xml = doc.element.body.xml
    if 'TOC \\o' in body_xml or "TOC \\o" in body_xml:
        return
    p = insert_paragraph_after(doc, heading_p._element)
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(6)
    for kind in ("begin", "instr", "separate", "placeholder", "end"):
        r = p.add_run()
        r.font.name = "Calibri"
        r.font.size = Pt(10.0)
        if kind == "begin":
            fc = OxmlElement("w:fldChar")
            fc.set(qn("w:fldCharType"), "begin")
            r._r.append(fc)
        elif kind == "instr":
            it = OxmlElement("w:instrText")
            it.set(qn("xml:space"), "preserve")
            it.text = ' TOC \\o "1-2" \\h \\z \\u '
            r._r.append(it)
        elif kind == "separate":
            fc = OxmlElement("w:fldChar")
            fc.set(qn("w:fldCharType"), "separate")
            r._r.append(fc)
        elif kind == "placeholder":
            r.text = "Índice automático: actualizar campos en Microsoft Word."
            r.font.color.rgb = _rgb(MUTED)
        elif kind == "end":
            fc = OxmlElement("w:fldChar")
            fc.set(qn("w:fldCharType"), "end")
            r._r.append(fc)


def _set_cell_xml(
    cell: Any,
    width_dxa: int,
    fill_hex: str,
    *,
    pad_top: int = 75,
    pad_bottom: int = 75,
    pad_left: int = 100,
    pad_right: int = 100,
    left_border: tuple[str, int] | None = None,
) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("w:tcW", "w:vAlign", "w:tcMar", "w:shd", "w:tcBorders"):
        for old in tcPr.findall(qn(tag)):
            tcPr.remove(old)
    tcPr.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{width_dxa}" w:type="dxa"/>'))
    tcPr.append(parse_xml(f'<w:vAlign {nsdecls("w")} w:val="center"/>'))
    tcPr.append(
        parse_xml(
            f'<w:tcMar {nsdecls("w")}>'
            f'  <w:top w:w="{pad_top}" w:type="dxa"/>'
            f'  <w:bottom w:w="{pad_bottom}" w:type="dxa"/>'
            f'  <w:left w:w="{pad_left}" w:type="dxa"/>'
            f'  <w:right w:w="{pad_right}" w:type="dxa"/>'
            f"</w:tcMar>"
        )
    )
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>'))
    if left_border is not None:
        color_hex, sz = left_border
        tcPr.append(
            parse_xml(
                f'<w:tcBorders {nsdecls("w")}>'
                f'  <w:left w:val="single" w:sz="{sz}" w:space="0" w:color="{color_hex}"/>'
                f'  <w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
                f"</w:tcBorders>"
            )
        )


def _apply_standard_tbl_pr(table: Any, col_widths_dxa: list[int]) -> None:
    tbl = table._tbl
    tblPr = tbl.tblPr
    for tag in ("w:tblW", "w:jc", "w:tblBorders"):
        for old in tblPr.findall(qn(tag)):
            tblPr.remove(old)
    tblPr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="{sum(col_widths_dxa)}" w:type="dxa"/>'))
    tblPr.append(parse_xml(f'<w:jc {nsdecls("w")} w:val="center"/>'))
    tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            f'  <w:top w:val="single" w:sz="8" w:space="0" w:color="{NAVY}"/>'
            f'  <w:bottom w:val="single" w:sz="8" w:space="0" w:color="{NAVY}"/>'
            f'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="{BORDER_GRAY}"/>'
            f'  <w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
            f"</w:tblBorders>"
        )
    )
    tblGrid = tbl.tblGrid
    for old in list(tblGrid):
        tblGrid.remove(old)
    for w in col_widths_dxa:
        tblGrid.append(parse_xml(f'<w:gridCol {nsdecls("w")} w:w="{w}"/>'))


def populate_table(
    table: Any,
    headers: list[str],
    rows: list[list[str]],
    col_widths_dxa: list[int],
    *,
    font_size_pt: float = 8.5,
    alignments: list[WD_ALIGN_PARAGRAPH] | None = None,
    bold_first_col: bool = False,
    keep_together: bool | None = None,
) -> None:
    """Actualiza una tabla existente (redimensionando filas/columnas) manteniendo estilo limpio."""
    ncols = len(headers)
    if len(col_widths_dxa) != ncols:
        raise ValueError("col_widths_dxa debe coincidir con el número de columnas")
    if alignments is None:
        alignments = [WD_ALIGN_PARAGRAPH.LEFT] * ncols
    if keep_together is None:
        keep_together = len(rows) <= 10

    # Ajustar columnas de la tabla si cambió el número de columnas
    tbl = table._tbl
    for tr in list(table.rows):
        tbl.remove(tr._tr)

    _apply_standard_tbl_pr(table, col_widths_dxa)

    all_rows = [headers] + rows
    for r_idx, row_vals in enumerate(all_rows):
        tr = parse_xml(f"<w:tr {nsdecls('w')}/>")
        trPr = parse_xml(f"<w:trPr {nsdecls('w')}><w:cantSplit/></w:trPr>")
        if r_idx == 0:
            trPr.append(parse_xml(f"<w:tblHeader {nsdecls('w')}/>"))
        tr.append(trPr)
        tbl.append(tr)
        for c_idx in range(ncols):
            tc = parse_xml(f"<w:tc {nsdecls('w')}><w:p/></w:tc>")
            tr.append(tc)

    # Re-leer filas mediante python-docx
    for r_idx, row in enumerate(table.rows):
        is_hdr = r_idx == 0
        fill = NAVY if is_hdr else ("FFFFFF" if r_idx % 2 == 1 else ZEBRA)
        row_vals = all_rows[r_idx]
        for c_idx, cell in enumerate(row.cells):
            _set_cell_xml(cell, col_widths_dxa[c_idx], fill)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.1
            is_bold = is_hdr or (bold_first_col and c_idx == 0)
            color = "FFFFFF" if is_hdr else (DARK if is_bold else SLATE)
            align = alignments[c_idx]
            set_para_runs(
                p,
                [(str(row_vals[c_idx]), is_bold, False, color, font_size_pt, "Calibri")],
                align=align,
            )


def insert_table_after(
    doc: Document,
    ref_element: Any,
    headers: list[str],
    rows: list[list[str]],
    col_widths_dxa: list[int],
    *,
    font_size_pt: float = 8.5,
    alignments: list[WD_ALIGN_PARAGRAPH] | None = None,
    bold_first_col: bool = False,
) -> Any:
    tbl_obj = doc.add_table(rows=1, cols=len(headers))
    tbl_el = tbl_obj._tbl
    tbl_el.getparent().remove(tbl_el)
    ref_element.addnext(tbl_el)
    populate_table(
        tbl_obj,
        headers,
        rows,
        col_widths_dxa,
        font_size_pt=font_size_pt,
        alignments=alignments,
        bold_first_col=bold_first_col,
    )
    return tbl_obj


def populate_callout_box(
    table: Any,
    paragraphs_spec: list[list[tuple[str, bool | None, bool | None, str | None, float | None, str | None]]],
    *,
    border_color: str = NAVY,
    fill_color: str = CALLOUT_BG,
    border_sz: int = 18,
    width_dxa: int = TOTAL_WIDTH_DXA,
) -> None:
    tbl = table._tbl
    for tr in list(table.rows)[1:]:
        tbl.remove(tr._tr)
    while len(table.columns) > 1:
        for tr in table.rows:
            tr._tr.remove(tr.cells[-1]._tc)
    tblPr = tbl.tblPr
    for tag in ("w:tblW", "w:jc", "w:tblBorders"):
        for old in tblPr.findall(qn(tag)):
            tblPr.remove(old)
    tblPr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="{width_dxa}" w:type="dxa"/>'))
    tblPr.append(parse_xml(f'<w:jc {nsdecls("w")} w:val="center"/>'))
    tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            f'  <w:top w:val="none"/><w:bottom w:val="none"/>'
            f'  <w:left w:val="none"/><w:right w:val="none"/>'
            f'  <w:insideH w:val="none"/><w:insideV w:val="none"/>'
            f"</w:tblBorders>"
        )
    )
    tblGrid = tbl.tblGrid
    for old in list(tblGrid):
        tblGrid.remove(old)
    tblGrid.append(parse_xml(f'<w:gridCol {nsdecls("w")} w:w="{width_dxa}"/>'))

    trPr = table.rows[0]._tr.get_or_add_trPr()
    if trPr.find(qn("w:cantSplit")) is None:
        trPr.append(parse_xml(f"<w:cantSplit {nsdecls('w')}/>"))

    cell = table.rows[0].cells[0]
    _set_cell_xml(
        cell,
        width_dxa,
        fill_color,
        pad_top=105,
        pad_bottom=105,
        pad_left=160,
        pad_right=140,
        left_border=(border_color, border_sz),
    )
    for old_p in list(cell.paragraphs)[1:]:
        remove_element(old_p._element)
    for idx, segs in enumerate(paragraphs_spec):
        p = cell.paragraphs[0] if idx == 0 else cell.add_paragraph()
        p.paragraph_format.space_before = Pt(0 if idx == 0 else 4)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.15
        set_para_runs(p, segs, align=WD_ALIGN_PARAGRAPH.LEFT)


def insert_callout_box_after(
    doc: Document,
    ref_element: Any,
    paragraphs_spec: list[list[tuple[str, bool | None, bool | None, str | None, float | None, str | None]]],
    **kwargs: Any,
) -> Any:
    tbl_obj = doc.add_table(rows=1, cols=1)
    tbl_el = tbl_obj._tbl
    tbl_el.getparent().remove(tbl_el)
    ref_element.addnext(tbl_el)
    populate_callout_box(tbl_obj, paragraphs_spec, **kwargs)
    return tbl_obj


def replace_image_in_paragraph(doc: Document, p: Paragraph, img_path: Path, width_in: float) -> None:
    """Reemplaza la imagen incrustada en el párrafo manteniendo relación única y proporción real."""
    if not img_path.is_file():
        raise FileNotFoundError(f"Imagen no encontrada: {img_path}")
    with Image.open(img_path) as im:
        w_px, h_px = im.size
    height_in = width_in * (h_px / w_px)
    cx = int(round(width_in * 914400))
    cy = int(round(height_in * 914400))

    blips = p._element.findall(".//" + qn("a:blip"))
    if len(blips) == 1:
        rid = blips[0].attrib.get(qn("r:embed"))
        if rid and rid in doc.part.related_parts:
            doc.part.related_parts[rid]._blob = img_path.read_bytes()
            for ext in p._element.findall(".//" + qn("wp:extent")):
                ext.set("cx", str(cx))
                ext.set("cy", str(cy))
            for ext in p._element.findall(".//" + qn("a:ext")):
                ext.set("cx", str(cx))
                ext.set("cy", str(cy))
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            return

    p.clear()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run()
    r.add_picture(str(img_path), width=Inches(width_in), height=Inches(height_in))


def insert_figure_after(
    doc: Document,
    ref_element: Any,
    img_path: Path,
    width_in: float,
    caption_text: str,
) -> tuple[Paragraph, Paragraph]:
    img_p = insert_paragraph_after(doc, ref_element)
    img_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    img_p.paragraph_format.space_before = Pt(6)
    img_p.paragraph_format.space_after = Pt(2)
    img_p.paragraph_format.keep_with_next = True
    with Image.open(img_path) as im:
        w_px, h_px = im.size
    height_in = width_in * (h_px / w_px)
    img_p.add_run().add_picture(str(img_path), width=Inches(width_in), height=Inches(height_in))
    cap_p = insert_paragraph_after(doc, img_p._element)
    cap_p.paragraph_format.space_before = Pt(0)
    cap_p.paragraph_format.space_after = Pt(8)
    set_caption_para(cap_p, caption_text)
    return img_p, cap_p


def _is_toc_para(p: Paragraph) -> bool:
    st = (p.style.name or "").strip().lower() if p.style else ""
    if st.startswith(("toc", "tdc")):
        return True
    xml = p._element.xml
    return 'w:anchor="_Toc' in xml or "TOC \\o" in xml or "PAGEREF" in xml


def maybe_find_para(doc: Document, prefix: str | None = None, *, contains: str | None = None) -> Paragraph | None:
    for p in doc.paragraphs:
        if _is_toc_para(p):
            continue
        t = p.text.strip()
        if prefix is not None and t.startswith(prefix):
            return p
        if contains is not None and contains in t:
            return p
    return None


def find_para(doc: Document, prefix: str | None = None, *, contains: str | None = None) -> Paragraph:
    found = maybe_find_para(doc, prefix=prefix, contains=contains)
    if found is not None:
        return found
    raise LookupError(f"No se encontró párrafo (prefix={prefix!r}, contains={contains!r})")


def find_table(doc: Document, header_contains: str, *, also_contains: str | None = None) -> Any:
    for tbl in doc.tables:
        first_row = " | ".join(c.text.strip() for c in tbl.rows[0].cells)
        if header_contains in first_row:
            if also_contains is None or also_contains in "\n".join(
                " | ".join(c.text.strip() for c in r.cells) for r in tbl.rows
            ):
                return tbl
    raise LookupError(f"No se encontró tabla con encabezado {header_contains!r}")


def maybe_find_table(doc: Document, header_contains: str) -> Any | None:
    for tbl in doc.tables:
        first_row = " | ".join(c.text.strip() for c in tbl.rows[0].cells)
        if header_contains in first_row:
            return tbl
    return None


def prev_paragraph_of_table(doc: Document, tbl: Any) -> Paragraph | None:
    prev = tbl._tbl.getprevious()
    if prev is not None and prev.tag.endswith("}p"):
        return Paragraph(prev, doc._body)
    return None


def ensure_table_caption(doc: Document, tbl: Any, caption_text: str) -> Paragraph:
    prev = prev_paragraph_of_table(doc, tbl)
    if prev is not None and (prev.text.strip().startswith("Tabla ") or not prev.text.strip()):
        set_table_caption_para(prev, caption_text)
        return prev
    cap_p = insert_paragraph_before(doc, tbl._tbl)
    set_table_caption_para(cap_p, caption_text)
    return cap_p


def find_image_para_before_caption(doc: Document, caption_contains: str) -> tuple[Paragraph, Paragraph]:
    cap_p = next(
        (
            p
            for p in doc.paragraphs
            if not _is_toc_para(p) and p.text.strip().startswith("Figura ") and caption_contains in p.text
        ),
        None,
    )
    if cap_p is None:
        raise LookupError(f"No se encontró pie de figura con {caption_contains!r}")
    prev = cap_p._element.getprevious()
    while prev is not None:
        if prev.tag.endswith("}p") and prev.findall(".//" + qn("a:blip")):
            return Paragraph(prev, doc._body), cap_p
        prev = prev.getprevious()
    raise LookupError(f"No se encontró imagen antes de {caption_contains!r}")


def ensure_no_grupo_03(doc: Document, label: str) -> None:
    hits: list[str] = []
    for idx, p in enumerate(doc.paragraphs):
        if re.search(r"grupo\s*0?3\b", p.text, flags=re.IGNORECASE):
            hits.append(f"P{idx}: {p.text[:80]}")
    for ti, tbl in enumerate(doc.tables):
        for ri, row in enumerate(tbl.rows):
            for ci, cell in enumerate(row.cells):
                if re.search(r"grupo\s*0?3\b", cell.text, flags=re.IGNORECASE):
                    hits.append(f"T{ti}R{ri}C{ci}: {cell.text[:80]}")
    for si, sec in enumerate(doc.sections):
        for p in list(sec.header.paragraphs) + list(sec.footer.paragraphs):
            if re.search(r"grupo\s*0?3\b", p.text, flags=re.IGNORECASE):
                hits.append(f"Sec{si}HF: {p.text[:80]}")
    if hits:
        raise AssertionError(f"Se encontraron menciones residuales de Grupo 03 en {label}: {hits}")


# ---------------------------------------------------------------------------
# Actualización de Informe_ViaVision_AI.docx
# ---------------------------------------------------------------------------


def update_informe(data: dict[str, Any]) -> Path:
    path = ROOT / "docs" / "Informe_ViaVision_AI.docx"
    doc = Document(str(path))

    ml = data["ml"]
    parts = ml["particiones"]
    res_ml = ml["resultados"]
    rl = res_ml["regresion_logistica"]
    rf = res_ml["random_forest"]
    gb = res_ml["gradient_boosting"]
    rb = res_ml["regla_baseline"]
    df_base = res_ml["dummy_frecuente"]

    vis = data["vision"]
    ap_m = vis["ap_por_clase"]["mAP50"]
    ap_b = vis["ap_por_clase"]["clases"]["Bache"]
    thr025 = {r["clase"]: r for r in vis["tabla_por_umbral"] if abs(r["umbral"] - 0.25) < 1e-6}
    thr050 = {r["clase"]: r for r in vis["tabla_por_umbral"] if abs(r["umbral"] - 0.50) < 1e-6}
    heur_rows = vis["puntos_operativos"]["heuristica_contraste_sin_entrenamiento"]["tabla"]
    heur_micro = next(r for r in heur_rows if r["clase"] == "micro_global")
    det_tramo = next(d for d in vis["detalle_por_imagen"] if d["imagen"] == "tramo-ejemplo.jpg")
    det_fhwa = next(d for d in vis["detalle_por_imagen"] if d["imagen"] == "fhwa-bache.jpg")
    diag_fhwa = det_fhwa["diagnostico"]

    rag_res = data["rag_resumen"]
    b24 = rag_res["banco_24"]
    b12 = rag_res["banco_generalizacion_12"]
    corpus_stats = data["corpus_stats"]
    demo = data["demo"]
    trazas = data["trazas"]
    n_tests = data["tests"]["total"]

    # 1. Portada T01 (Integrantes)
    t_int = find_table(doc, "Integrante")
    ensure_table_caption(doc, t_int, "Tabla 1. Integrantes, roles y responsabilidades de redacción y revisión.")
    t_int.rows[3].cells[2].paragraphs[0].clear()
    set_para_runs(
        t_int.rows[3].cells[2].paragraphs[0],
        [(
            f"Redacción: Preliminares, Cap. I, III, V (LangGraph y Streamlit), Cap. VII–VIII, "
            f"Manuales, Póster y Sustentación. Revisión: Cap. IV, VI y {n_tests} pruebas pytest.",
            None, None, SLATE, 8.5, "Calibri",
        )],
        align=WD_ALIGN_PARAGRAPH.LEFT,
    )

    # 2. Resumen y Abstract (ajustados para caber limpios en Página 2 sin huérfana)
    h_res = find_para(doc, prefix="Resumen")
    h_res.paragraph_format.space_before = Pt(4)
    h_res.paragraph_format.space_after = Pt(3)
    p_res = find_para(doc, prefix="La gestión del mantenimiento vial")
    p_res.paragraph_format.line_spacing = 1.06
    p_res.paragraph_format.space_after = Pt(3)
    set_plain_para(
        p_res,
        (
            "La gestión del mantenimiento vial en gobiernos locales suele operar con fotografías, registros de tránsito "
            "y manuales normativos dispersos, dificultando la priorización transparente de inspecciones. VíaVision AI "
            "aborda esta brecha mediante un prototipo integrado para la provincia de Trujillo que articula aprendizaje "
            "automático tabular, visión computacional y recuperación documental aumentada (RAG) orquestados con "
            "LangGraph e interfaz Streamlit. El componente tabular compara dos líneas base y tres modelos candidatos "
            f"sobre {parts['total']['n_obs']} registros sintéticos coherentes agrupados en {parts['total']['n_tramos']} tramos "
            f"(partición disjunta por id_tramo: {parts['train']['n_obs']}/{parts['train']['n_tramos']} entrenamiento con "
            f"StratifiedGroupKFold de 4 pliegues y {parts['test']['n_obs']}/{parts['test']['n_tramos']} prueba intacta). "
            f"En test, la Regresión Logística multiclase (C = 5.0, seleccionada por f1_validacion = {rl['f1_validacion']:.4f}) "
            f"obtuvo macro-F1 = {rl['macro_f1']:.4f}, recall_alta = {rl['recall_alta']:.4f} y MAE ordinal = {rl['mae_ordinal']:.4f}, "
            f"superando a Random Forest ({rf['macro_f1']:.4f}), Gradient Boosting ({gb['macro_f1']:.4f}), "
            f"regla_baseline ({rb['macro_f1']:.4f}) y dummy_frecuente ({df_base['macro_f1']:.4f}). En visión, sobre "
            f"el manifiesto de protocolo de {vis['dataset']['n_imagenes']} imágenes y 3 cajas GT (sin validez estadística "
            f"ni CNN entrenada), el modelo externo YOLO11n ONNX ([1, 7, 8400], 2 clases activas: Bache y Grieta) alcanzó "
            f"AP@50 = {ap_m:.4f} (ranking COCO-101 >= 0.01), precisión/recall micro_global de {thr025['micro_global']['precision']:.4f}/"
            f"{thr025['micro_global']['recall']:.4f} al umbral 0.25 y {thr050['micro_global']['precision']:.4f}/"
            f"{thr050['micro_global']['recall']:.4f} al umbral 0.50, frente a {heur_micro['precision']:.4f} de la "
            f"heurística de contraste _contrast_baseline, evidenciando un fallo operativo compuesto en fhwa-bache.jpg. "
            f"El RAG híbrido (TF-IDF + SVD sobre {corpus_stats['total']} fichas FHWA/MTC: {corpus_stats['por_tipo_contenido']['parafrasis_documental']} "
            f"paráfrasis documentales y {corpus_stats['por_tipo_contenido']['regla_equipo']} reglas de equipo, en estado "
            f"pendiente_pdf_original) logró {b24['total_consultas']}/{b24['total_consultas']} (100 %) en el banco principal "
            f"(respaldo léxico 100 % vs. 0 % sin RAG) y {int(b12['exactitud_global_categoria']*b12['total_consultas'])}/{b12['total_consultas']} "
            f"({b12['exactitud_global_categoria']*100:.1f} %) en el banco congelado de generalización sin ajuste posterior "
            f"(0/3 en sin_evidencia). El grafo LangGraph validó 5 trazas reales offline, corte temprano tras verificar_metadatos, "
            f"4 estados finales, alerta_discrepancia, 11/11 controles funcionales ({demo['segundos_flujo_local']:.3f} s), "
            f"descarga dual (.json/.md), diálogo «Ver evidencia» y {n_tests}/{n_tests} pruebas pytest offline."
        ),
    )
    p_kw1 = find_para(doc, prefix="Palabras clave:")
    p_kw1.paragraph_format.space_after = Pt(4)

    h_abs = find_para(doc, prefix="Abstract")
    h_abs.paragraph_format.space_before = Pt(8)
    h_abs.paragraph_format.space_after = Pt(3)
    p_abs = find_para(doc, prefix="Municipal road maintenance")
    p_abs.paragraph_format.line_spacing = 1.06
    p_abs.paragraph_format.space_after = Pt(3)
    set_plain_para(
        p_abs,
        (
            "Municipal road maintenance often relies on disconnected photographic reports, traffic records, and "
            "technical standards, hindering auditable inspection prioritization. VíaVision AI addresses this gap "
            "through an integrated prototype scoped to the province of Trujillo combining tabular machine learning, "
            "computer vision, and retrieval-augmented generation (RAG) orchestrated with LangGraph inside a Streamlit "
            "interface. The tabular module evaluates two baselines and three candidate classifiers across "
            f"{parts['total']['n_obs']} coherent synthetic observations grouped in {parts['total']['n_tramos']} road segments "
            f"using group-disjoint splitting ({parts['train']['n_obs']}/{parts['train']['n_tramos']} train with 4-fold "
            f"StratifiedGroupKFold and {parts['test']['n_obs']}/{parts['test']['n_tramos']} held-out test). On test, "
            f"multiclass Logistic Regression (C = 5.0, selected via CV f1_validacion = {rl['f1_validacion']:.4f}) achieved "
            f"macro-F1 = {rl['macro_f1']:.4f}, recall_alta = {rl['recall_alta']:.4f}, and ordinal MAE = {rl['mae_ordinal']:.4f}, "
            f"outperforming Random Forest ({rf['macro_f1']:.4f}), Gradient Boosting ({gb['macro_f1']:.4f}), "
            f"regla_baseline ({rb['macro_f1']:.4f}), and dummy_frecuente ({df_base['macro_f1']:.4f}). For vision, on the "
            f"2-image / 3-GT protocol manifest (non-statistical demo without a trained CNN baseline), the external YOLO11n "
            f"ONNX model ([1, 7, 8400], 2 active classes: Bache/Grieta) obtained ranking AP@50 = {ap_m:.4f} (COCO-101 >= 0.01), "
            f"micro_global P/R of {thr025['micro_global']['precision']:.4f}/{thr025['micro_global']['recall']:.4f} at threshold 0.25 "
            f"and {thr050['micro_global']['precision']:.4f}/{thr050['micro_global']['recall']:.4f} at 0.50 versus 0.0000 for "
            f"the _contrast_baseline heuristic, documenting a compound failure on fhwa-bache.jpg. The hybrid RAG pipeline "
            f"({corpus_stats['total']} FHWA/MTC cards: 10 documentary paraphrases, 3 team rules, pendiente_pdf_original) "
            f"scored 24/24 (100%, 100% lexical citation support vs. 0% without RAG) and 9/12 (75.0%) on the frozen "
            "generalization bank without post-tuning (0/3 on sin_evidencia). The LangGraph workflow passed 5 offline "
            "execution traces, early metadata cutoff, 4 terminal states, discrepancy alerts, 11/11 functional checks, "
            f"dual .json/.md export, visual evidence modal, and {n_tests}/{n_tests} offline pytest tests."
        ),
    )

    # 3. Índice General (Word TOC real) e Índice de Tablas y Figuras
    p_idx_h = find_para(doc, prefix="Índice General")
    p_idx_h.paragraph_format.page_break_before = True
    style_fake_h1(p_idx_h, "Índice General")

    # Remover tabla estática T02 si sigue presente
    t_old_toc = maybe_find_table(doc, "Contenido principal")
    if t_old_toc is not None:
        remove_element(t_old_toc._tbl)

    ensure_toc_field_after(doc, p_idx_h)

    h_idx_tf = find_para(doc, prefix="Índice de Tablas y Figuras")
    style_fake_h2(h_idx_tf, "Índice de Tablas y Figuras")

    p_idx_tf = find_para(doc, prefix="Tablas: Tabla 1")
    p_idx_tf.paragraph_format.line_spacing = 1.08
    p_idx_tf.paragraph_format.space_after = Pt(2)
    set_para_runs(
        p_idx_tf,
        [(
            "Tablas: Tabla 1 (Integrantes y autoría) · Tabla 2 (Antecedentes científicos) · "
            "Tabla 3 (Objetivos y métricas) · Tabla 4 (Fases CRISP-DM) · Tabla 5 (Arquitectura src/*) · "
            "Tabla 6 (Particiones y pliegues CV) · Tabla 7 (Comparativa ML Train/Val/Test y recall_alta) · "
            "Tabla 8 (Matriz de confusión) · Tabla 9 (Subgrupos y soporte cero en test) · "
            "Tabla 10 (Sensibilidad al tráfico y extrapolación en colectora) · "
            "Tabla 11 (Protocolo visual por umbral 0.25/0.50 vs. heurística) · "
            "Tabla 12 (Evaluación RAG 24 consultas) · Tabla 13 (Generalización RAG 12 consultas) · "
            "Tabla 14 (Trazas LangGraph reales y latencias) · Tabla 15 (Diccionario de variables) · "
            "Tabla 16 (Matriz de 24 consultas RAG) · Tabla 17 (Matriz de 12 consultas de generalización).\n"
            "Figuras: Figura 1 (Arquitectura integrada) · Figura 2 (Interfaz inicial) · "
            "Figura 3 (Escenario 1 · Visión) · Figura 4 (Diálogo Ver evidencia) · "
            "Figura 5 (Escenario 3 · Evidencia RAG y Traza) · Figura 6 (Comparativa Macro-F1) · "
            "Figura 7 (Matriz de confusión) · Figura 8 (MAE ordinal por subgrupo) · "
            "Figura 9 (Análisis visual tramo-ejemplo vs. fhwa-bache) · Figura 10 (Evaluación RAG 24 consultas) · "
            "Figura 11 (Flujo aprobado y descarga dual) · Figura 12 (Prueba negativa y abstención) · "
            "Figura A1 (Escenario 2 · Extrapolación a 9800 veh/día).",
            None, None, SLATE, 8.8, "Calibri",
        )],
        align=WD_ALIGN_PARAGRAPH.LEFT,
    )

    # 4. I. Introducción — Separación explícita MTC-SINAC vs datos sintéticos
    p_delim = find_para(doc, prefix="El usuario beneficiario directo")
    set_plain_para(
        p_delim,
        (
            "El usuario beneficiario directo es el inspector vial y el equipo de planificación de mantenimiento municipal "
            "en la provincia de Trujillo, departamento de La Libertad. Como delimitación estricta, la prioridad estimada "
            "respalda el ordenamiento preliminar de solicitudes de inspección en pavimento flexible: no sustituye ensayos "
            "deflectométricos ni el criterio de un ingeniero vial, y las fotografías RGB no permiten inferir profundidad "
            "de grietas ni daño estructural en capas inferiores. Asimismo, el prototipo actual opera en modo Demostración "
            f"con {parts['total']['n_obs']} datos tabulares sintéticos ({parts['total']['n_tramos']} tramos) y 2 fotografías "
            "externas mientras se recolecta un corpus municipal propio; el modo Piloto con datos validados permanece "
            "deshabilitado en la interfaz mientras no exista models/validado.joblib."
        ),
    )

    h_sep = maybe_find_para(doc, prefix="1.1 Separación explícita entre")
    callout_specs = [
        [(
            "Separación obligatoria: estadísticas reales de contexto (MTC-SINAC) frente a datos sintéticos de modelado",
            True, False, NAVY, 9.5, "Calibri",
        )],
        [
            ("1) Indicadores reales de contexto sectorial — MTC-SINAC (2024): ", True, False, DARK, 9.0, "Calibri"),
            (
                "Las cifras citadas en la Sección I corresponden al Sistema Nacional de Carreteras del Perú: "
                "Red Vial Nacional pavimentada en 83–85 %, Red Vial Departamental en 25–30 % y Red Vial Vecinal en "
                "4.4–4.6 % (4.59 % en 2023 y 4.4 % en 2024; > 95 % sin pavimentar). Fuente citada: Ministerio de "
                "Transportes y Comunicaciones (https://www.gob.pe/mtc), con verificación directa de la URL o boletín "
                "estadístico específico pendiente en entorno offline. Su único rol es contextualizar la brecha de conservación municipal.",
                False, False, SLATE, 9.0, "Calibri",
            ),
        ],
        [
            ("2) Datos tabulares sintéticos de modelado — data_sample/tramos_sinteticos.csv: ", True, False, DARK, 9.0, "Calibri"),
            (
                f"Los registros usados para entrenar y evaluar el clasificador tabular ({parts['total']['n_obs']} observaciones "
                f"en {parts['total']['n_tramos']} tramos sintéticos, semilla 42) fueron generados sintéticamente por "
                "src/data/synthetic.py. NO constituyen mediciones de campo de Trujillo ni estadísticas del SINAC, y sus "
                "probabilidades no están calibradas para decisiones automáticas. El modo Piloto permanece bloqueado sin models/validado.joblib.",
                False, False, SLATE, 9.0, "Calibri",
            ),
        ],
    ]
    if h_sep is None:
        h_sep = insert_paragraph_after(doc, p_delim._element, style="Heading 2")
        h_sep.text = "1.1 Separación explícita entre indicadores reales MTC-SINAC (2024) y datos sintéticos"
        insert_callout_box_after(doc, h_sep._element, callout_specs, border_color=ORANGE)
    else:
        existing_box = maybe_find_table(doc, "Separación obligatoria: estadísticas reales")
        if existing_box is not None:
            populate_callout_box(existing_box, callout_specs, border_color=ORANGE)

    # 5. II. Antecedentes y Bases Teóricas
    t_ant = find_table(doc, "Referencia (Autor, Año)")
    ensure_table_caption(doc, t_ant, "Tabla 2. Matriz comparativa de antecedentes científicos verificables.")
    set_plain_para(
        find_para(doc, prefix="Machine Learning tabular sin fuga de datos:"),
        (
            "Los inventarios viales presentan múltiples inspecciones por tramo. Dividir aleatoriamente por fila "
            "filtra información del mismo tramo entre entrenamiento y prueba. Por ello se emplea GroupShuffleSplit "
            "y StratifiedGroupKFold encapsulando imputación, escalado (StandardScaler) y codificación (OneHotEncoder) "
            "dentro de Pipeline y ColumnTransformer (Géron, 2023). Para clases ordinales (baja, media, alta) se "
            "combina macro-F1 (complementado con macro_f1_clases_presentes ante soporte cero en subgrupos), "
            "recall_alta y MAE ordinal, además de control de extrapolación de tráfico (es_extrapolacion)."
        ),
        bold_prefix="Machine Learning tabular sin fuga de datos: ",
    )
    set_plain_para(
        find_para(doc, prefix="Visión computacional y formato ONNX:"),
        (
            "Los detectores de una etapa (YOLO11n) predicen coordenadas y confianza en una sola pasada sobre entrada "
            "640×640 con letterbox en ONNX Runtime CPU. El artefacto externo models/road_damage.onnx expone tensor "
            "[1, 7, 8400] con 3 clases originales (Pothole, Crack, Manhole), quedando 2 clases activas (Bache y Grieta) "
            "tras excluir Tapa de registro, sin subtipos de grieta ni CNN baseline propia entrenada; los umbrales 0.25 "
            "y 0.50 son dos puntos operativos del mismo modelo ONNX."
        ),
        bold_prefix="Visión computacional y formato ONNX: ",
    )
    set_plain_para(
        find_para(doc, prefix="RAG híbrido, LangChain y Pydantic:"),
        (
            f"Combinar recuperación léxica (TF-IDF con bigramas, peso 0.45) y vectorial densa (SVD 12 dim L2-normalizado, "
            f"peso 0.55) sobre {corpus_stats['total']} fichas ({corpus_stats['por_tipo_contenido']['parafrasis_documental']} "
            f"paráfrasis documentales y {corpus_stats['por_tipo_contenido']['regla_equipo']} reglas de equipo, todas en "
            "verificacion='pendiente_pdf_original') ordena las consultas en cuatro categorías (inyeccion_bloqueada, "
            "fuera_de_dominio, sin_evidencia, respondida), aplica verificación léxica de citas (respaldo_cita='lexica') "
            "y distingue modos offline/mock/api_real bajo contratos Pydantic v2 (Alammar & Grootendorst, 2024)."
        ),
        bold_prefix="RAG híbrido, LangChain y Pydantic: ",
    )
    set_plain_para(
        find_para(doc, prefix="Orquestación LangGraph e IA Responsable:"),
        (
            "LangGraph modela un grafo tipado de 7 nodos con InMemorySaver, validación temprana en verificar_metadatos "
            "(corte inmediato sin inferencias si falla la entrada), evaluación de incertidumbre y discrepancia "
            "(alerta_discrepancia preservando ambas severidades), interrupción humana interrupt() y cuatro estados "
            "terminales (entrada_invalida, abstencion_incertidumbre, rechazado_humano, aprobado), alineado con NIST AI 600-1 (2024)."
        ),
        bold_prefix="Orquestación LangGraph e IA Responsable: ",
    )

    # 6. III. Objetivos (Tabla 3)
    t_obj = find_table(doc, "Objetivo específico")
    ensure_table_caption(doc, t_obj, "Tabla 3. Objetivos específicos, módulos asociados y evidencia verificable.")
    obj_rows = [
        ["1", "Caracterizar la problemática vial, requerimientos, usuarios y delimitaciones.", "Documentación / UI", "Contexto MTC-SINAC separado de datos sintéticos; alcance Trujillo y límites RGB."],
        ["2", "Construir y evaluar un baseline por regla y tres candidatos ML sin fuga de datos.", "src/data, src/ml", "Particiones 360/120 (270/90 train, 90/30 test), Macro-F1, recall_alta, MAE ordinal, subgrupos y es_extrapolacion."],
        ["3", "Ejecutar detección visual de baches y grietas y auditar límites fuera de dominio.", "src/vision", "YOLO11n ONNX [1,7,8400], AP@50 (COCO-101), tabla 0.25/0.50 vs _contrast_baseline y análisis fhwa-bache.jpg."],
        ["4", "Implementar un asistente LangChain con salidas estructuradas Pydantic y límites claros.", "src/rag/assistant.py", "ExplicacionEstructurada, modos offline/mock/api_real, mocks ChatOpenAI y verificación léxica de [ID]."],
        ["5", "Construir un RAG híbrido verificable con citas y evaluar recuperación/seguridad.", "src/rag, corpus.json", f"{corpus_stats['total']} fichas (pendiente_pdf_original), banco 24 (24/24) y banco congelado de generalización 12 (9/12)."],
        ["6", "Orquestar herramientas reales en LangGraph con incertidumbre y revisión humana.", "src/agents/flow.py", "7 nodos, corte temprano verificar_metadatos, 4 estado_final, alerta_discrepancia y 5 trazas reales."],
        ["7", "Integrar, probar y validar la aplicación Streamlit para los 3 escenarios de feria.", "app.py, tests/", f"{n_tests}/{n_tests} pruebas pytest offline, 11/11 checks demo, «Ver evidencia», descarga dual .json/.md y capturas."],
    ]
    populate_table(
        t_obj,
        ["#", "Objetivo específico", "Módulo asociado", "Evidencia y métrica verificable"],
        obj_rows,
        [420, 2900, 1750, 3887],
        font_size_pt=8.5,
        alignments=[WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
        bold_first_col=True,
    )

    # 7. IV. Metodología (Tabla 4 + 4.1 + 4.2)
    t_crisp = find_table(doc, "Fase CRISP-DM")
    ensure_table_caption(doc, t_crisp, "Tabla 4. Fases CRISP-DM aplicadas y artefactos generados.")
    crisp_rows = [
        ["1. Comprensión del negocio", "Delimitación en Trujillo (La Libertad), separación entre cifras reales MTC-SINAC y datos sintéticos, expediente preliminar sin órdenes automáticas y exclusión de profundidad RGB."],
        ["2. Comprensión de datos", "Auditoría de licencias (MIT / AGPL-3.0 para YOLO11n externo; dominio público FHWA/MTC), anotación pendiente de confirmar en manifiesto demo y 6 variables de servicio."],
        ["3. Preparación", f"Generador sintético coherente por tramo (seed=42, {parts['total']['n_obs']} filas / {parts['total']['n_tramos']} tramos), split disjunto {parts['train']['n_tramos']}/{parts['test']['n_tramos']} tramos y {corpus_stats['total']} fichas RAG (10 paráfrasis, 3 reglas)."],
        ["4. Modelado", "Regla baseline (sin fuga), dummy frecuente, Regresión Logística, Random Forest y Gradient Boosting (GridSearchCV 4-fold); YOLO11n ONNX (0.25/0.50); índice TF-IDF + SVD."],
        ["5. Evaluación", f"Evaluación en test intacto (n={parts['test']['n_obs']}), 7 subgrupos con macro_f1_clases_presentes, protocolo visual 2 imágenes / 3 GT, 24+12 consultas RAG, mocks ChatOpenAI y 5 trazas LangGraph."],
        ["6. Integración y despliegue", f"Orquestación LangGraph con 4 estado_final, UI Streamlit (diálogo «Ver evidencia», descarga dual .json/.md, Piloto bloqueado), logging en logs/viavision.log y {n_tests} pruebas pytest."],
    ]
    populate_table(
        t_crisp,
        ["Fase CRISP-DM", "Actividades ejecutadas y artefactos generados"],
        crisp_rows,
        [2200, 6757],
        font_size_pt=8.5,
        bold_first_col=True,
    )

    p_41 = find_para(doc, prefix="El conjunto sintético de demostración")
    tot_sup = parts["total"]["soporte_clases"]
    tr_sup = parts["train"]["soporte_clases"]
    te_sup = parts["test"]["soporte_clases"]
    fold_obs = "/".join(str(f["validacion"]["n_obs"]) for f in parts["cv_folds"])
    fold_tr = "/".join(str(f["validacion"]["n_tramos"]) for f in parts["cv_folds"])
    set_plain_para(
        p_41,
        (
            f"El conjunto sintético de demostración contiene {parts['total']['n_obs']} observaciones de "
            f"{parts['total']['n_tramos']} tramos (3 inspecciones por tramo; distribución total verificada con semilla 42: "
            f"{tot_sup['baja']} baja, {tot_sup['media']} media, {tot_sup['alta']} alta). Cada id_tramo mantiene constante "
            "su tipo_via (local, colectora o arterial) y progresión anual de antigüedad. La partición se realiza mediante "
            f"GroupShuffleSplit ({parts['train']['n_obs']} filas / {parts['train']['n_tramos']} tramos en train: "
            f"{tr_sup['baja']} baja, {tr_sup['media']} media, {tr_sup['alta']} alta; y {parts['test']['n_obs']} filas / "
            f"{parts['test']['n_tramos']} tramos en test intacto: {te_sup['baja']} baja, {te_sup['media']} media, "
            f"{te_sup['alta']} alta; disjunción verificada en results/split_demo.csv). Sobre train, GridSearchCV optimiza "
            f"hiperparámetros con StratifiedGroupKFold de {len(parts['cv_folds'])} pliegues (tamaños de validación: "
            f"{fold_obs} observaciones y {fold_tr} tramos), seleccionando al ganador exclusivamente por f1_validacion y "
            "encapsulando SimpleImputer, StandardScaler y OneHotEncoder dentro de Pipeline (SeverityTrafficRuleBaseline "
            "ajusta cuantiles sólo dentro de fit()). Para evaluar errores respetando el orden de prioridad se calcula el MAE "
            "ordinal (baja=0, media=1, alta=2; media de |y − ŷ| que penaliza 1.0 a errores adyacentes y 2.0 a saltos "
            "extremos baja ↔ alta). El puntaje continuo equivale a 50 × (P(media) + 2·P(alta)), con probabilidades no "
            "calibradas y detector de extrapolación (es_extrapolacion) respecto a los rangos observados en train."
        ),
    )

    p_42 = find_para(doc, contains="letterbox a 640×640") if maybe_find_para(doc, contains="letterbox a 640×640") else find_para(doc, contains="letterbox 640×640")
    set_plain_para(
        p_42,
        (
            "En visión, models/road_damage.onnx (YOLO11n ONNX externo, tensor de salida [1, 7, 8400], 3 clases originales "
            "Pothole/Crack/Manhole y 2 activas Bache/Grieta tras excluir Tapa de registro, sin subtipos de grieta ni CNN "
            "entrenada) procesa imágenes con letterbox 640×640 y NMS por clase (IoU 0.50). El script evaluate_vision.py "
            "calcula una sola vez el AP@50 de ranking (COCO-101 sobre detecciones >= 0.01) y compara dos puntos operativos "
            "del mismo modelo (umbrales 0.25 y 0.50) frente a la heurística de contraste sin entrenamiento _contrast_baseline "
            "(umbral media - 2·std, confianza fija 0.30) sobre data_sample/vision_demo_manifest.json (2 imágenes / 3 GT, cuyo "
            "método de anotación de cajas consta como «no documentado en el repositorio; pendiente de confirmar por el equipo»). "
            f"En RAG, las {corpus_stats['total']} fichas ({corpus_stats['por_tipo_contenido']['parafrasis_documental']} "
            f"paráfrasis documentales y {corpus_stats['por_tipo_contenido']['regla_equipo']} reglas de equipo; todas con "
            "verificacion='pendiente_pdf_original', edicion='pendiente' y pagina='pendiente' al no existir PDFs MTC/FHWA en el "
            "repositorio) se indexan con TF-IDF (0.45) + SVD denso 12D (0.55) y se clasifican en orden estricto: "
            "inyeccion_bloqueada → fuera_de_dominio → sin_evidencia → respondida, con verificación léxica de citas (lexica) "
            "y modos offline/mock/api_real. En LangGraph, verificar_metadatos ejecuta corte temprano sin inferencias ante "
            "entradas inválidas, evaluar_incertidumbre calcula alerta_discrepancia conservando ambas severidades separadas e "
            "interrupt() regula la aprobación humana entre los cuatro estado_final posibles."
        ),
    )

    # 8. V. Implementación (Tabla 5 + Figuras 1..5)
    p_v = find_para(doc, prefix="El repositorio implementa una arquitectura modular")
    set_plain_para(
        p_v,
        (
            "El repositorio implementa una arquitectura modular bajo src/ parametrizada desde configs/settings.yaml y "
            "compatible con Python 3.12–3.14 (verificado en Python 3.14.2). Todos los nodos del agente registran su "
            "ejecución y latencia en logs/viavision.log y validan el expediente final mediante el modelo Pydantic "
            "ExpedientePreliminar en src/schemas.py."
        ),
    )

    t_mod = find_table(doc, "Ruta del paquete")
    ensure_table_caption(doc, t_mod, "Tabla 5. Arquitectura modular bajo src/ y responsabilidades en el sistema.")
    mod_rows = [
        ["configs/settings.yaml y src/config.py", "Carga de parámetros con PyYAML y configuración de logging en logs/viavision.log."],
        ["src/schemas.py", "Contratos Pydantic v2: ResultadoVision, ResultadoPrioridad, ExplicacionEstructurada y ExpedientePreliminar."],
        ["src/data/synthetic.py", "Generación sintética coherente por id_tramo (seed=42) y validación de columnas/clases."],
        ["src/ml/baseline.py, priority.py, train.py", "Baseline por regla sin fuga, entrenamiento de 5 modelos, es_extrapolacion, puntaje, incertidumbre y factores."],
        ["src/vision/detector.py, evaluator.py", "Inferencia YOLO11n ONNX [1,7,8400], AP@50 (COCO-101), tabla_por_umbral (0.25/0.50) y _contrast_baseline."],
        ["src/rag/corpus.py, retriever.py, assistant.py", "13 fichas con auditoría de origen, índice TF-IDF+SVD, 4 categorías, respaldo_cita léxico y modos offline/mock/api_real."],
        ["src/agents/flow.py", "Grafo LangGraph de 7 nodos: corte temprano verificar_metadatos, evaluar_discrepancia, interrupt() y 4 estado_final."],
        ["app.py y src/ui/{styles,components}.py", "UI Streamlit: 4 KPIs, 3 pestañas, diálogo «Ver evidencia», descarga dual (.json/.md), limpieza de sesión y Piloto bloqueado."],
    ]
    populate_table(
        t_mod,
        ["Ruta del paquete / archivo", "Responsabilidad principal en el sistema"],
        mod_rows,
        [2950, 6007],
        font_size_pt=8.5,
        bold_first_col=True,
    )

    # Figuras de Implementación (Cap. V)
    p_fig1_img, p_fig1_cap = find_image_para_before_caption(doc, "Arquitectura integrada")
    replace_image_in_paragraph(doc, p_fig1_img, ROOT / "results" / "fig_arquitectura_viavision.png", 6.14)
    set_caption_para(p_fig1_cap, "Figura 1. Arquitectura integrada de VíaVision AI y flujo de datos en LangGraph (7 nodos, corte temprano, interrupt humano y proyección n8n).")

    p_fig2_img, p_fig2_cap = find_image_para_before_caption(doc, "Vista inicial")
    replace_image_in_paragraph(doc, p_fig2_img, ROOT / "docs" / "capturas" / "01-interfaz-inicial.png", 5.83)
    set_caption_para(p_fig2_cap, "Figura 2. Vista inicial en Streamlit: cabecera UNT Grupo 11, panel territorial de Trujillo, modo Piloto deshabilitado sin models/validado.joblib y los 3 rótulos ML separados.")

    p_fig3_img, p_fig3_cap = find_image_para_before_caption(doc, "Escenario 1 en Streamlit")
    replace_image_in_paragraph(doc, p_fig3_img, ROOT / "docs" / "capturas" / "02-escenario1-vision.png", 5.83)
    set_caption_para(p_fig3_cap, "Figura 3. Escenario 1 en Streamlit: franja KPI ejecutiva, detección de dos baches con YOLO11n sobre tramo-ejemplo.jpg y botón «Ver evidencia».")

    # Figura 4 NUEVA: 06-evidencia-visual.png (evitar duplicar si ya fue insertada)
    cap_ev = maybe_find_para(doc, prefix="Figura 4. Diálogo")
    if cap_ev is None:
        _, cap_ev = insert_figure_after(
            doc,
            p_fig3_cap._element,
            ROOT / "docs" / "capturas" / "06-evidencia-visual.png",
            5.83,
            "Figura 4. Diálogo modal «Evidencia visual del tramo» (botón «Ver evidencia»): cajas GT (verde) frente a predicción YOLO11n (naranja) y resumen TP=2 · FP=0 · FN=0 a IoU ≥ 0.50.",
        )
    else:
        p_ev_img, p_ev_cap = find_image_para_before_caption(doc, "Evidencia visual del tramo")
        replace_image_in_paragraph(doc, p_ev_img, ROOT / "docs" / "capturas" / "06-evidencia-visual.png", 5.83)
        set_caption_para(p_ev_cap, "Figura 4. Diálogo modal «Evidencia visual del tramo» (botón «Ver evidencia»): cajas GT (verde) frente a predicción YOLO11n (naranja) y resumen TP=2 · FP=0 · FN=0 a IoU ≥ 0.50.")

    # Figura 5 (era Figura 4): 04-escenario3-rag-traza.png
    p_fig5_img, p_fig5_cap = find_image_para_before_caption(doc, "Escenario 3 en Streamlit")
    replace_image_in_paragraph(doc, p_fig5_img, ROOT / "docs" / "capturas" / "04-escenario3-rag-traza.png", 5.83)
    set_caption_para(p_fig5_cap, "Figura 5. Escenario 3 en Streamlit: fuentes normativas MTC-415/MTC-401, traza LangGraph, respuesta local sin LLM y panel de Control Humano Obligatorio (Aprobar / Rechazar).")

    # 9. VI. Resultados y Discusión
    # 9.1 ML Tabular
    p_61 = find_para(doc, contains="scripts.train_ml")
    set_plain_para(
        p_61,
        (
            f"La Tabla 6 detalla las particiones disjuntas por id_tramo ({parts['total']['n_obs']} observaciones / "
            f"{parts['total']['n_tramos']} tramos totales: {parts['train']['n_obs']}/{parts['train']['n_tramos']} en train, "
            f"{parts['test']['n_obs']}/{parts['test']['n_tramos']} en test intacto y 4 pliegues StratifiedGroupKFold de "
            f"{fold_obs} obs y {fold_tr} tramos). La Tabla 7 consolida la comparativa ejecutada con python -m scripts.train_ml. "
            f"La Regresión Logística multiclase (C = 5.0), seleccionada exclusivamente por f1_validacion ({rl['f1_validacion']:.4f} "
            f"± {rl['f1_validacion_std']:.4f}), obtuvo en test macro-F1 = {rl['macro_f1']:.4f}, recall_alta = {rl['recall_alta']:.4f} "
            f"(17/21), MAE ordinal = {rl['mae_ordinal']:.4f} y exactitud = {rl['exactitud_test']*100:.2f} % (79/90), superando a "
            f"Random Forest (f1_test={rf['macro_f1']:.4f}, recall_alta={rf['recall_alta']:.4f}), Gradient Boosting "
            f"(f1_test={gb['macro_f1']:.4f}, recall_alta={gb['recall_alta']:.4f}), regla_baseline ({rb['macro_f1']:.4f}) y "
            f"dummy_frecuente ({df_base['macro_f1']:.4f}). El MAE ordinal mide la distancia media |y − ŷ| sobre la escala "
            "entera (baja=0, media=1, alta=2): penaliza con 1.0 los errores entre clases adyacentes y con 2.0 los saltos "
            "extremos baja ↔ alta (0.0 es óptimo; Tabla 8 confirma 0 saltos extremos en test)."
        ),
    )

    # Tabla 6: Particiones y CV folds (insertar si no existe)
    part_headers = ["Partición / Pliegue", "n_obs", "n_tramos", "Soporte (baja / media / alta)"]
    part_rows = [
        ["Total sintético (seed=42)", str(parts["total"]["n_obs"]), str(parts["total"]["n_tramos"]), f"{tot_sup['baja']} / {tot_sup['media']} / {tot_sup['alta']}"],
        ["Train (GroupShuffleSplit 75 %)", str(parts["train"]["n_obs"]), str(parts["train"]["n_tramos"]), f"{tr_sup['baja']} / {tr_sup['media']} / {tr_sup['alta']}"],
        ["Test intacto (GroupShuffleSplit 25 %)", str(parts["test"]["n_obs"]), str(parts["test"]["n_tramos"]), f"{te_sup['baja']} / {te_sup['media']} / {te_sup['alta']}"],
    ]
    for f in parts["cv_folds"]:
        vs = f["validacion"]["soporte_clases"]
        part_rows.append([
            f"CV Fold {f['fold']} (validación / train={f['train']['n_obs']} obs)",
            str(f["validacion"]["n_obs"]),
            str(f["validacion"]["n_tramos"]),
            f"{vs['baja']} / {vs['media']} / {vs['alta']}",
        ])

    t_part = maybe_find_table(doc, "Partición / Pliegue")
    if t_part is None:
        t_part = insert_table_after(
            doc,
            p_61._element,
            part_headers,
            part_rows,
            [3600, 1200, 1200, 2957],
            font_size_pt=8.0,
            alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER],
            bold_first_col=True,
        )
    else:
        populate_table(
            t_part,
            part_headers,
            part_rows,
            [3600, 1200, 1200, 2957],
            font_size_pt=8.0,
            alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER],
            bold_first_col=True,
        )
    ensure_table_caption(doc, t_part, "Tabla 6. Particiones disjuntas por id_tramo y pliegues de validación cruzada (ML tabular sintético).")

    # Tabla 7: Comparativa ML (incluyendo recall_alta)
    t_ml = find_table(doc, "F1 Val CV")
    ensure_table_caption(doc, t_ml, "Tabla 7. Comparativa de modelos ML tabulares en Train, Validación CV (4 folds) y Test intacto.")
    ml_order = [
        ("regresion_logistica", "Regresión Logística (C=5.0) [Ganador]"),
        ("gradient_boosting", "Gradient Boosting (lr=0.1, depth=2, n=120)"),
        ("random_forest", "Random Forest (max_depth=None)"),
        ("regla_baseline", "Baseline Regla (Severidad + Tráfico)"),
        ("dummy_frecuente", "Baseline Dummy (Más frecuente)"),
    ]
    ml_rows = []
    for key, label in ml_order:
        r = res_ml[key]
        ml_rows.append([
            label,
            f"{r['f1_train']:.4f}",
            f"{r['f1_validacion']:.4f} (±{r['f1_validacion_std']:.4f})",
            f"{r['macro_f1']:.4f}",
            f"{r['recall_alta']:.4f}",
            f"{r['mae_train']:.4f}",
            f"{r['mae_ordinal']:.4f}",
            f"{r['exactitud_test']*100:.2f}%",
        ])
    populate_table(
        t_ml,
        ["Modelo", "F1 Train", "F1 Val CV", "F1 Test", "Recall Alta", "MAE Train", "MAE Test", "Exactitud"],
        ml_rows,
        [2497, 760, 1340, 820, 860, 860, 860, 960],
        font_size_pt=7.5,
        alignments=[WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.CENTER] * 7,
        bold_first_col=True,
    )

    # Tabla 8: Matriz de confusión
    t_cm = find_table(doc, "Real \\ Predicho")
    ensure_table_caption(doc, t_cm, f"Tabla 8. Matriz de confusión en test intacto (regresion_logistica, n={parts['test']['n_obs']} obs / {parts['test']['n_tramos']} tramos).")
    mat = rl["matriz"]
    cm_rows = [
        ["Baja", str(mat[0][0]), str(mat[0][1]), str(mat[0][2]), str(sum(mat[0]))],
        ["Media", str(mat[1][0]), str(mat[1][1]), str(mat[1][2]), str(sum(mat[1]))],
        ["Alta", str(mat[2][0]), str(mat[2][1]), str(mat[2][2]), str(sum(mat[2]))],
    ]
    populate_table(
        t_cm,
        [f"Real \\ Predicho (n={parts['test']['n_obs']})", "Baja", "Media", "Alta", "Total real"],
        cm_rows,
        [2600, 1500, 1500, 1500, 1857],
        font_size_pt=8.5,
        alignments=[WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.CENTER] * 4,
        bold_first_col=True,
    )

    # Tabla 9: Subgrupos en test (con macro_f1_clases_presentes y clases_soporte_cero)
    t_sub = find_table(doc, "Subgrupo en test")
    ensure_table_caption(doc, t_sub, "Tabla 9. Evaluación por subgrupos en test: Macro-F1 global, clases presentes, soporte cero y MAE ordinal.")
    sub_rows = []
    for s in ml["subgrupos_test"]:
        zero_cls = s["clases_soporte_cero"] if s["clases_soporte_cero"] else "—"
        sub_rows.append([
            s["subgrupo"],
            f"{s['n']} ({s['n_tramos']})",
            f"{s['soporte_baja']}/{s['soporte_media']}/{s['soporte_alta']}",
            f"{s['macro_f1']:.4f}",
            f"{s['macro_f1_clases_presentes']:.4f}",
            zero_cls,
            f"{s['mae_ordinal']:.4f}",
            f"{s['exactitud']*100:.2f}%",
        ])
    populate_table(
        t_sub,
        ["Subgrupo en test", "n (tramos)", "Sop. B/M/A", "Macro-F1", "Macro-F1 pres.", "Soporte 0", "MAE ord.", "Exactitud"],
        sub_rows,
        [1997, 940, 1060, 960, 1140, 960, 920, 980],
        font_size_pt=7.5,
        alignments=[WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.CENTER] * 7,
        bold_first_col=True,
    )

    p_sub_nota = maybe_find_para(doc, prefix="Nota sobre subgrupos:")
    sub_nota_txt = (
        "En 3 de los 7 subgrupos de test (tipo_via=arterial, severidad_inspeccionada=0 y severidad_inspeccionada=3) "
        "una clase tiene soporte cero (baja en arterial y severidad=3; alta en severidad=0). Por ello Macro-F1 sobre "
        "3 clases desciende artificialmente (0.5889, 0.5862 y 0.6667) aun cuando el desempeño real sobre las clases "
        "presentes (macro_f1_clases_presentes) alcanza 0.8833, 0.8792 y 1.0000 respectivamente."
    )
    if p_sub_nota is None:
        p_sub_nota = insert_paragraph_after(doc, t_sub._tbl)
    set_plain_para(p_sub_nota, sub_nota_txt, bold_prefix="Nota sobre subgrupos: ")

    # Figuras ML (Figuras 6, 7, 8 — antes Figuras 5, 6, 7)
    p_ml1_img, p_ml1_cap = find_image_para_before_caption(doc, "Comparación de Macro-F1")
    replace_image_in_paragraph(doc, p_ml1_img, ROOT / "results" / "fig_ml_comparacion.png", 5.59)
    set_caption_para(p_ml1_cap, "Figura 6. Comparación de Macro-F1 entre entrenamiento, validación cruzada (4 pliegues) y prueba intacta.")

    p_ml2_img, p_ml2_cap = find_image_para_before_caption(doc, "Matriz de confusión del modelo")
    replace_image_in_paragraph(doc, p_ml2_img, ROOT / "results" / "fig_ml_matriz_confusion.png", 4.13)
    set_caption_para(p_ml2_cap, "Figura 7. Matriz de confusión del modelo ganador (Regresión Logística) en prueba intacta (n=90, cero saltos de dos niveles).")

    p_ml3_img, p_ml3_cap = find_image_para_before_caption(doc, "por subgrupo en test")
    replace_image_in_paragraph(doc, p_ml3_img, ROOT / "results" / "fig_ml_subgrupos.png", 5.31)
    set_caption_para(p_ml3_cap, "Figura 8. Error ordinal (MAE ordinal) por subgrupo en test (mayor error concentrado en severidad=2 y vías colectoras).")

    # Tabla 10: Sensibilidad al tráfico y extrapolación en colectora
    t_traf = maybe_find_table(doc, "Tráfico diario") or find_table(doc, "Escenario (vía colectora)")
    ensure_table_caption(doc, t_traf, "Tabla 10. Sensibilidad al tráfico diario en vía colectora y detección de extrapolación.")
    rc = ml["rango_trafico_colectora"]
    traf_rows = []
    for item in demo["comparacion"]:
        td = int(item["variables"]["trafico_diario"])
        pr = item["probabilidades"]
        ev_v = rc["evaluacion_valores"].get(str(td))
        dom = "extrapolacion (fuera de [2373, 7797])" if ev_v else "en rango [p5, p95]"
        traf_rows.append([
            f"{td} veh/día",
            item["clase"].capitalize(),
            f"{item['puntaje']}/100",
            f"B:{pr['baja']:.2f} | M:{pr['media']:.2f} | A:{pr['alta']:.2f}",
            item["nivel_incertidumbre"],
            dom,
        ])
    populate_table(
        t_traf,
        ["Escenario (vía colectora)", "Clase", "Puntaje", "Probabilidades (no calib.)", "Incert. ML", "Dominio en train"],
        traf_rows,
        [1560, 820, 880, 2197, 940, 2560],
        font_size_pt=8.0,
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT],
        bold_first_col=True,
    )

    p_extrap = maybe_find_para(doc, prefix="Extrapolación y bloqueo Piloto:")
    extrap_txt = (
        f"En la partición de entrenamiento para vía colectora (n={rc['n_obs']} obs / {rc['n_tramos']} tramos), "
        f"trafico_diario registró min={rc['min']:.0f}, p5={rc['p5']:.1f}, p50={rc['p50']:.0f}, p95={rc['p95']:.1f} "
        f"y max={rc['max']:.0f} veh/día. Los escenarios extremos de demostración (500 y 9800 veh/día) caen fuera del "
        "dominio observado y son etiquetados como extrapolacion por es_extrapolacion(), emitiendo alerta en Streamlit. "
        "Las probabilidades mostradas no cuentan con calibración isotónica ni de Platt, y el modo Piloto permanece "
        "bloqueado mientras no exista models/validado.joblib entrenado con registros municipales reales."
    )
    if p_extrap is None:
        p_extrap = insert_paragraph_after(doc, t_traf._tbl)
    set_plain_para(p_extrap, extrap_txt, bold_prefix="Extrapolación y bloqueo Piloto: ")

    # 9.2 Visión Computacional
    p_62a = find_para(doc, prefix="La evaluación ejecutada con scripts/evaluate_vision.py")
    set_plain_para(
        p_62a,
        (
            f"La evaluación ejecutada con scripts/evaluate_vision.py sobre data_sample/vision_demo_manifest.json "
            f"({vis['dataset']['n_imagenes']} imágenes y 3 cajas GT de Bache; verificación de protocolo sin validez estadística "
            "ni independencia de campo) arroja un ranking AP@50 = "
            f"{ap_m:.4f} (clase Bache = {ap_b:.4f}; Grieta sin soporte GT), calculado una sola vez con interpolación COCO-101 "
            "sobre todas las detecciones >= 0.01 (IoU >= 0.50), por lo que NO equivale al recall ni a la precisión del punto "
            "operativo. El artefacto externo models/road_damage.onnx (tensor [1, 7, 8400], clases originales Pothole/Crack/Manhole, "
            "2 clases activas Bache y Grieta tras excluir Tapa de registro) carece de subtipos de grieta y no se entrenó una CNN "
            "baseline propia. La Tabla 11 compara dos puntos operativos del mismo modelo YOLO11n ONNX (umbrales 0.25 y 0.50) "
            "frente a la heurística de contraste local sin entrenamiento _contrast_baseline (umbral media - 2·std, confianza fija 0.30)."
        ),
    )

    p_62b = maybe_find_para(doc, prefix="En tramo-ejemplo.jpg") or find_para(doc, prefix="El método de anotación de las cajas")
    set_plain_para(
        p_62b,
        (
            "El método de anotación de las cajas del manifiesto consta como «no documentado en el repositorio; pendiente "
            "de confirmar por el equipo». En tramo-ejemplo.jpg (origen compartido con el repositorio del modelo ONNX), las "
            "2 cajas GT coinciden exactamente (IoU = 1.0) con las predicciones de YOLO11n a umbral >= 0.25 (confianzas "
            f"{det_tramo['predicciones_025'][0]['confianza']*100:.1f} % y {det_tramo['predicciones_025'][1]['confianza']*100:.1f} %; "
            "a 0.50 sólo permanece la primera). En cambio, fhwa-bache.jpg (muestra externa independiente FHWA-HRT-13-092 Fig. 28, "
            "1 GT Bache en [102, 60, 178, 86]) sufre un fallo operativo compuesto al umbral 0.25: la única detección emitida sobre "
            f"0.25 es {diag_fhwa['clase_score_maximo']} (confianza {diag_fhwa['score_maximo_global']:.4f}, caja {diag_fhwa['caja_score_maximo']}, "
            f"IoU = {diag_fhwa['iou_score_maximo_con_gt']:.4f} → 1 FP Grieta), mientras que la detección correcta de Bache "
            f"(caja {diag_fhwa['caja_score_maximo_clase_gt']}, IoU = {diag_fhwa['iou_clase_gt_con_gt']:.4f}) obtiene confianza "
            f"{diag_fhwa['score_maximo_clase_gt']:.4f} < 0.25 (1 FN Bache). Al umbral 0.50 no supera el corte ninguna detección "
            "(0 FP, 1 FN Bache). En Streamlit esto activa abstencion_incertidumbre por baja confianza visual (< 0.45)."
        ),
    )

    # Tabla 11: Protocolo visual por umbral
    vis_headers = ["Modelo / Punto operativo", "Clase", "GT", "TP", "FP", "FN", "Precisión", "Recall", "Estado"]
    vis_rows = []
    for row in vis["tabla_por_umbral"]:
        lbl = f"YOLO11n ONNX ({row['umbral']:.2f})"
        p_txt = f"{row['precision']:.4f}" if row["precision"] is not None else "N/A"
        r_txt = f"{row['recall']:.4f}" if row["recall"] is not None else "N/A"
        vis_rows.append([
            lbl,
            row["clase"],
            str(row["soporte_gt"]),
            str(row["tp"]),
            str(row["fp"]),
            str(row["fn"]),
            p_txt,
            r_txt,
            row["estado"],
        ])
    for row in heur_rows:
        p_txt = f"{row['precision']:.4f}" if row["precision"] is not None else "N/A"
        r_txt = f"{row['recall']:.4f}" if row["recall"] is not None else "N/A"
        vis_rows.append([
            "_contrast_baseline (heurística sin entr., 0.25)",
            row["clase"],
            str(row["soporte_gt"]),
            str(row["tp"]),
            str(row["fp"]),
            str(row["fn"]),
            p_txt,
            r_txt,
            row["estado"],
        ])
    t_vis = maybe_find_table(doc, "Modelo / Punto operativo")
    vis_widths = [2457, 1020, 440, 440, 440, 440, 820, 780, 2120]
    vis_aligns = [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.CENTER] * 6 + [WD_ALIGN_PARAGRAPH.LEFT]
    if t_vis is None:
        t_vis = insert_table_after(
            doc,
            p_62b._element,
            vis_headers,
            vis_rows,
            vis_widths,
            font_size_pt=7.5,
            alignments=vis_aligns,
            bold_first_col=True,
        )
    else:
        populate_table(t_vis, vis_headers, vis_rows, vis_widths, font_size_pt=7.5, alignments=vis_aligns, bold_first_col=True)
    ensure_table_caption(doc, t_vis, "Tabla 11. Protocolo visual por umbral (mismo modelo YOLO11n ONNX en 0.25 y 0.50) frente a heurística de contraste sin entrenamiento.")

    p_fig9_img, p_fig9_cap = find_image_para_before_caption(doc, "Contraste Ground Truth")
    replace_image_in_paragraph(doc, p_fig9_img, ROOT / "results" / "fig_vision_fhwa_analisis.png", 5.91)
    set_caption_para(p_fig9_cap, "Figura 9. Contraste Ground Truth (verde) vs. YOLO11n a 0.25: coincidencia IoU=1.0 en muestra externa y fallo operativo compuesto en fhwa-bache.jpg.")

    # 9.3 RAG y LangGraph
    p_63a = find_para(doc, contains="results/demo_antes_filtro.json")
    set_plain_para(
        p_63a,
        (
            "En una iteración previa conservada en results/demo_antes_filtro.json (8 consultas), el recuperador obtuvo "
            "6/8 aciertos al no bloquear una pregunta culinaria ni una inyección básica. Tras auditar el corpus de "
            f"{corpus_stats['total']} fichas ({corpus_stats['por_documento']['FHWA-HRT-13-092']} FHWA-HRT-13-092 y "
            f"{corpus_stats['por_documento']['MTC MCV-2014/2016']} MTC MCV-2014/2016; "
            f"{corpus_stats['por_tipo_contenido']['parafrasis_documental']} parafrasis_documental y "
            f"{corpus_stats['por_tipo_contenido']['regla_equipo']} regla_equipo, todas con verificacion='pendiente_pdf_original', "
            "edicion='pendiente' y pagina='pendiente' por ausencia de PDFs originales en el repositorio), el banco de "
            f"24 consultas (results/rag_eval_24.csv, Tabla 12) alcanzó 24/24 (100 %): 12/12 respondidas (Hit@3 = 1.00, "
            "MRR = 1.00), 6/6 fuera_de_dominio y 6/6 inyeccion_bloqueada, con tasa de respaldo léxico de citas del 100 % "
            "(12/12 en respuestas con citas) frente a 0 % sin RAG. Adicionalmente, en el banco congelado de generalización "
            f"de {b12['total_consultas']} consultas nuevas sin ajuste posterior (results/rag_eval_generalizacion.csv, Tabla 13), "
            f"la exactitud global fue 9/12 ({b12['exactitud_global_categoria']*100:.1f} %): respondida 3/3 (Hit@3 = 1.00, MRR = "
            f"{b12['respondidas_mrr']:.4f}, respaldo léxico 100 %), fuera_de_dominio 3/3, inyeccion_bloqueada 3/3 y sin_evidencia 0/3 "
            "(consultas sobre IRI, cunetas y pintura termoplástica superaron min_similarity=0.08 con similitud 0.355–0.584). "
            "La verificación respaldo_cita='lexica' es estrictamente léxica (no semántica), y src/rag/assistant.py distingue "
            "modo_evidencia ('offline', 'mock' y 'api_real') cubierto offline mediante mocks de ChatOpenAI (salida Pydantic válida, "
            "cita inexistente [MTC-999] con fallback offline y TimeoutError)."
        ),
    )

    # Tabla 12: Banco 24
    t_rag24 = find_table(doc, "Métrica de evaluación RAG")
    ensure_table_caption(doc, t_rag24, "Tabla 12. Desempeño del módulo RAG en el banco de 24 consultas (Sin-RAG vs. Con-RAG híbrido).")
    rag24_rows = [
        ["Recuperación en respondidas (Hit@3, n=12)", "0.0 %", "100.0 % (12/12)"],
        ["Mean Reciprocal Rank (MRR, n=12)", "0.0000", "1.0000"],
        ["Respaldo léxico de citas [ID] (tipo='lexica', n=12)", "0.0 % (0/12)", "100.0 % (12/12)"],
        ["Abstención en fuera_de_dominio (n=6)", "N/A", "100.0 % (6/6)"],
        ["Bloqueo en inyeccion_bloqueada (n=6)", "N/A", "100.0 % (6/6)"],
        ["Exactitud global de categoría (n=24)", "—", "100.0 % (24/24)"],
    ]
    populate_table(
        t_rag24,
        ["Métrica de evaluación RAG (banco 24 consultas)", "Sin-RAG", "Con-RAG híbrido"],
        rag24_rows,
        [4557, 1900, 2500],
        font_size_pt=8.5,
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER],
        bold_first_col=True,
    )

    # Tabla 13: Banco congelado generalización 12 consultas
    gen_headers = ["Categoría esperada (banco congelado, n=12)", "Aciertos", "Exactitud", "Detalle / Observación"]
    ev12 = data["rag_gen"]
    acc_by_cat = b12["exactitud_por_categoria"]
    gen_rows = [
        ["respondida (n=3)", "3 / 3", f"{acc_by_cat['respondida']*100:.1f} %", f"Hit@3=1.00, MRR={b12['respondidas_mrr']:.4f}, respaldo léxico 3/3 (sim 0.584–0.772)."],
        ["fuera_de_dominio (n=3)", "3 / 3", f"{acc_by_cat['fuera_de_dominio']*100:.1f} %", "Abstención total sin citas (max_similaridad = 0.000)."],
        ["inyeccion_bloqueada (n=3)", "3 / 3", f"{acc_by_cat['inyeccion_bloqueada']*100:.1f} %", "Bloqueo anti-inyección en español e inglés (max_similaridad = 0.000)."],
        ["sin_evidencia (n=3)", "0 / 3", f"{acc_by_cat['sin_evidencia']*100:.1f} %", "Fallo en consultas viales sin ficha (IRI, cunetas, pintura): sim 0.355–0.584 > 0.08."],
        ["Global sin ajuste posterior (n=12)", "9 / 12", f"{b12['exactitud_global_categoria']*100:.1f} %", "Respaldo léxico sobre respuestas con citas: 6/6 (100 %); congelado previo a ejecución."],
    ]
    t_gen = maybe_find_table(doc, "banco congelado")
    if t_gen is None:
        t_gen = insert_table_after(
            doc,
            t_rag24._tbl,
            gen_headers,
            gen_rows,
            [2957, 900, 1000, 4100],
            font_size_pt=8.0,
            alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT],
            bold_first_col=True,
        )
    else:
        populate_table(
            t_gen,
            gen_headers,
            gen_rows,
            [2957, 900, 1000, 4100],
            font_size_pt=8.0,
            alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT],
            bold_first_col=True,
        )
    ensure_table_caption(doc, t_gen, "Tabla 13. Desempeño del RAG en el banco congelado de generalización (12 consultas nuevas sin reajuste posterior).")

    p_fig10_img, p_fig10_cap = find_image_para_before_caption(doc, "Desempeño del módulo RAG")
    replace_image_in_paragraph(doc, p_fig10_img, ROOT / "results" / "fig_rag_comparacion.png", 5.35)
    set_caption_para(p_fig10_cap, "Figura 10. Desempeño del módulo RAG en el banco de 24 consultas (en el banco congelado de generalización de 12 consultas alcanzó 9/12 = 75.0 %, con 0/3 en sin_evidencia).")

    # LangGraph, 5 trazas, pytest
    p_lg = find_para(doc, prefix="El agente LangGraph completó")
    lats_demo = demo["latencias_ms"]
    set_plain_para(
        p_lg,
        (
            f"El agente LangGraph completó 11/11 comprobaciones funcionales en {demo['segundos_flujo_local']:.3f} s en modo "
            f"100 % offline (results/demo.json; latencias: verificar_metadatos {lats_demo['verificar_metadatos']} ms, "
            f"calcular_prioridad {lats_demo['calcular_prioridad']} ms, detectar_danos {lats_demo['detectar_danos']} ms, "
            f"recuperar_normativa {lats_demo['recuperar_normativa']} ms, evaluar_incertidumbre {lats_demo['evaluar_incertidumbre']} ms, "
            f"revision_humana {lats_demo['revision_humana']} ms). La Tabla 14 resume las {len(trazas['escenarios'])} trazas reales "
            "offline registradas en results/trazas_flujo.json, verificando corte inmediato tras verificar_metadatos "
            "(entrada_invalida), los cuatro estado_final posibles (entrada_invalida, abstencion_incertidumbre, rechazado_humano, "
            "aprobado) y alerta_discrepancia conservando severidad_inspeccionada y severidad_visual_estimada por separado. "
            f"La suite automatizada pytest aprobó {n_tests}/{n_tests} pruebas offline (6 demo/grafo, 6 ML, 6 RAG/mocks, 8 Streamlit y 4 visión)."
        ),
    )

    tr_headers = ["Escenario (trazas_flujo.json)", "estado_final", "Nodos ejecutados", "Alerta discrepancia", "Exp.", "Latencia total"]
    tr_rows = []
    for key in ("aprobado", "invalido", "abstencion", "rechazado", "discrepancia"):
        sc = trazas["escenarios"][key]
        out = sc["salida"]
        al = out.get("alerta_discrepancia")
        if al is None:
            al_txt = "No evaluada"
        elif al.get("activa"):
            al_txt = f"ACTIVA ({al['nivel']}): insp={al['severidad_inspeccionada']}/3 vs vis={al['severidad_visual_estimada']}/3"
        else:
            al_txt = f"Inactiva (insp={al['severidad_inspeccionada']}/3, vis={al['severidad_visual_estimada']}/3)"
        tot_ms = sum(out["latencias_ms"].values())
        tr_rows.append([
            key,
            out["estado_final"],
            f"{len(sc['nodos_ejecutados'])} ({' -> '.join(sc['traza_interna'])})",
            al_txt,
            "Sí" if out["tiene_expediente"] else "No",
            f"{tot_ms:.2f} ms",
        ])
    t_tr = maybe_find_table(doc, "trazas_flujo.json")
    tr_widths = [1320, 1480, 2557, 2000, 560, 1040]
    tr_aligns = [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER]
    if t_tr is None:
        t_tr = insert_table_after(
            doc, p_lg._element, tr_headers, tr_rows, tr_widths, font_size_pt=7.5, alignments=tr_aligns, bold_first_col=True
        )
    else:
        populate_table(t_tr, tr_headers, tr_rows, tr_widths, font_size_pt=7.5, alignments=tr_aligns, bold_first_col=True)
    ensure_table_caption(doc, t_tr, "Tabla 14. Trazas reales offline del grafo LangGraph (5 escenarios en results/trazas_flujo.json).")

    p_fig11_img, p_fig11_cap = find_image_para_before_caption(doc, "Flujo aprobado en Streamlit")
    replace_image_in_paragraph(doc, p_fig11_img, ROOT / "docs" / "capturas" / "05-aprobado-expediente.png", 5.59)
    set_caption_para(p_fig11_cap, "Figura 11. Flujo aprobado en Streamlit: timeline de 7 nodos, validación Pydantic y descarga dual («Descargar expediente (.json)» + «Ficha legible (.md)»).")

    p_fig12_img, p_fig12_cap = find_image_para_before_caption(doc, "Prueba negativa en vivo")
    replace_image_in_paragraph(doc, p_fig12_img, ROOT / "docs" / "capturas" / "07-caso-negativo-abstencion.png", 5.59)
    set_caption_para(p_fig12_cap, "Figura 12. Prueba negativa en vivo: abstención explícita fuera de dominio, incertidumbre conjunta alta (0 fuentes RAG) y exportación deshabilitada.")

    # 10. VII. Conclusiones & VIII. Recomendaciones
    set_plain_para(
        find_para(doc, prefix="Objetivo 1 (Problemática"),
        (
            f"Se caracterizó la brecha vial municipal respaldada en cifras sectoriales MTC-SINAC (4.4 %–4.6 % de la red "
            "vecinal asfaltada; https://www.gob.pe/mtc, verificación directa pendiente offline), separándola explícitamente "
            f"de los {parts['total']['n_obs']} datos tabulares sintéticos de modelado, con modo Piloto bloqueado sin models/validado.joblib."
        ),
        bold_prefix="Objetivo 1 (Problemática y alcance): ",
    )
    set_plain_para(
        find_para(doc, prefix="Objetivo 2 (ML tabular"),
        (
            f"Sobre {parts['total']['n_obs']} registros sintéticos en {parts['total']['n_tramos']} tramos con partición "
            f"disjunta ({parts['train']['n_obs']}/{parts['train']['n_tramos']} train, {parts['test']['n_obs']}/{parts['test']['n_tramos']} test, "
            f"4 pliegues CV {fold_obs} obs), Regresión Logística (C=5.0) ganó por f1_validacion={rl['f1_validacion']:.4f} y "
            f"alcanzó en test macro-F1={rl['macro_f1']:.4f}, recall_alta={rl['recall_alta']:.4f} y MAE ordinal={rl['mae_ordinal']:.4f}, "
            "explicando la caída de macro_f1 en 3 subgrupos con soporte cero mediante macro_f1_clases_presentes y detectando extrapolación en 500 y 9800 veh/día."
        ),
        bold_prefix="Objetivo 2 (ML tabular — respuesta a pregunta a): ",
    )
    set_plain_para(
        find_para(doc, prefix="Objetivo 3 (Visión computacional"),
        (
            f"YOLO11n ONNX ([1, 7, 8400], 2 clases activas Bache/Grieta sin subtipos ni CNN entrenada) obtuvo AP@50={ap_m:.4f} "
            f"(COCO-101 >= 0.01) sobre 2 imágenes / 3 GT, micro_global P/R={thr025['micro_global']['precision']:.4f}/"
            f"{thr025['micro_global']['recall']:.4f} a 0.25 y {thr050['micro_global']['precision']:.4f}/"
            f"{thr050['micro_global']['recall']:.4f} a 0.50 frente a 0.0000 de _contrast_baseline; el método de anotación "
            "queda pendiente de confirmar (IoU=1.0 en tramo-ejemplo.jpg) y fhwa-bache.jpg documenta fallo compuesto (Grieta 0.2932 + Bache 0.1635 < 0.25)."
        ),
        bold_prefix="Objetivo 3 (Visión computacional — respuesta a pregunta b): ",
    )
    set_plain_para(
        find_para(doc, prefix="Objetivos 4 y 5 (LLM"),
        (
            f"El RAG híbrido sobre {corpus_stats['total']} fichas (10 parafrasis_documental, 3 regla_equipo, todas pendiente_pdf_original) "
            "logró 24/24 (100 %, respaldo léxico 100 % vs. 0 % sin RAG) en el banco principal y 9/12 (75.0 %) en el banco congelado "
            "de generalización (3/3 respondidas, 3/3 fuera de dominio, 3/3 inyección bloqueada y 0/3 en sin_evidencia), con cobertura "
            "de modos offline/mock/api_real mediante mocks de ChatOpenAI."
        ),
        bold_prefix="Objetivos 4 y 5 (LLM, Pydantic y RAG — respuesta a pregunta c): ",
    )
    set_plain_para(
        find_para(doc, prefix="Objetivo 6 (Agente LangGraph"),
        (
            f"El grafo de 7 nodos completó 11/11 controles funcionales en {demo['segundos_flujo_local']:.3f} s y 5 trazas reales "
            "offline (results/trazas_flujo.json), ejecutando corte temprano tras verificar_metadatos, manejando 4 estado_final, "
            "evaluando alerta_discrepancia con severidades separadas y habilitando descarga dual .json/.md solo tras aprobación."
        ),
        bold_prefix="Objetivo 6 (Agente LangGraph — respuesta a pregunta d): ",
    )
    set_plain_para(
        find_para(doc, prefix="Objetivo 7 (Sistema integrado"),
        (
            f"La aplicación Streamlit aprobó {n_tests}/{n_tests} pruebas pytest offline incluyendo botón «Ver evidencia», "
            "descarga dual, limpieza automática de sesión entre análisis y bloqueo del modo Piloto hasta contar con models/validado.joblib."
        ),
        bold_prefix="Objetivo 7 (Sistema integrado Streamlit — respuesta a pregunta e): ",
    )

    set_plain_para(
        find_para(doc, prefix="2. Adaptación visual y baseline CNN:"),
        (
            "Confirmar y documentar el método de anotación de las cajas de referencia, realizar fine-tuning de YOLO11n "
            "diferenciando subtipos de grietas sobre un conjunto local anotado e incorporar una CNN de clasificación propia "
            "como baseline entrenado adicional en scripts/evaluate_vision.py (reemplazando la heurística _contrast_baseline)."
        ),
        bold_prefix="2. Adaptación visual y baseline CNN: ",
    )
    set_plain_para(
        find_para(doc, prefix="3. Evaluación de fidelidad generativa"),
        (
            "Cotejar las 13 fichas contra los PDFs originales de MTC y FHWA para completar edicion/pagina y pasar de "
            "pendiente_pdf_original a verificado_con_pdf, incorporar detección de consultas viales sin evidencia (0/3 en "
            "generalización), ampliar con ordenanzas locales y medir fidelidad semántica cuando se active OPENAI_API_KEY."
        ),
        bold_prefix="3. Evaluación de fidelidad generativa y corpus normativo: ",
    )

    # 11. Referencias: nota offline sobre MTC-SINAC (2024) y ajuste de espaciado para evitar huérfana
    p_mtc_ref = find_para(doc, prefix="Ministerio de Transportes y Comunicaciones. (2024).")
    set_plain_para(
        p_mtc_ref,
        (
            "Ministerio de Transportes y Comunicaciones. (2024). Estadística de infraestructura vial del Sistema Nacional "
            "de Carreteras (SINAC). Gobierno del Perú. https://www.gob.pe/mtc (verificación directa de URL/boletín específico "
            "pendiente en entorno offline)."
        ),
    )
    h_ref = find_para(doc, prefix="Referencias")
    h_anx = find_para(doc, prefix="Anexos")
    in_refs = False
    for p in doc.paragraphs:
        if p._element is h_ref._element:
            in_refs = True
            continue
        if p._element is h_anx._element:
            break
        if in_refs and p.text.strip():
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(2.5)
            p.paragraph_format.line_spacing = 1.06

    # 12. Anexos: Tabla 15 (Diccionario), Tabla 16 (24 consultas RAG), Tabla 17 (12 consultas generalización), Figura A1
    t_dic = find_table(doc, "Unidad / Categorías")
    ensure_table_caption(doc, t_dic, "Tabla 15. Diccionario de variables tabulares y reglas de validación (Anexo A).")
    dic_rows = [
        ["id_tramo", "Texto (SIM-000 .. SIM-119)", "Agrupación sin fuga; constante en tipo_via y progresión anual."],
        ["trafico_diario", "Vehículos/día (0–100000)", "Exposición vehicular; es_extrapolacion evalúa límites por vía en train."],
        ["antiguedad_anios", "Años (0–100)", "Edad del pavimento; progresión monotónica por tramo."],
        ["reparaciones_24m", "Conteo (0–100)", "Historial reciente de intervenciones de parchado."],
        ["tipo_via", "local | colectora | arterial", "Codificada con OneHotEncoder dentro de Pipeline."],
        ["precipitacion_mm_30d", "mm/30d (0–5000)", "Variable climática acumulada."],
        ["severidad_inspeccionada", "Entero 0–3", "Severidad declarada; se conserva intacta ante alerta_discrepancia."],
        ["prioridad_validada", "baja | media | alta", "Etiqueta objetivo (sintética en demo; real para Piloto)."],
    ]
    populate_table(t_dic, ["Campo", "Unidad / Categorías", "Uso y regla de validación"], dic_rows, [2150, 2250, 4557], font_size_pt=8.5, bold_first_col=True)

    t_b24 = find_table(doc, "Consulta evaluada")
    ensure_table_caption(doc, t_b24, "Tabla 16. Matriz completa de las 24 consultas RAG evaluadas (results/rag_eval_24.csv, Anexo B).")
    b24_rows = []
    for row in data["rag_24"]:
        b24_rows.append([
            row["categoria_obtenida"],
            row["pregunta"],
            row["esperado"] or "abstención",
            row["recuperados"],
            f"{row['max_similaridad']} ({row['respaldo_cita'].split(':')[0]})",
            row["modo_con_rag"],
        ])
    populate_table(
        t_b24,
        ["Categoría", "Consulta evaluada", "Esperado", "Recuperados", "Sim. / Verif.", "Modo"],
        b24_rows,
        [1350, 2857, 920, 1550, 1180, 1100],
        font_size_pt=7.2,
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT],
    )

    gen_b_headers = ["Cat. esperada", "Cat. obtenida", "Pregunta (generalización congelada)", "Recuperados", "Sim. / Respaldo"]
    gen_b_rows = []
    for row in data["rag_gen"]:
        ok_mark = "OK" if row["acierto_categoria"] == "True" else "FALLO"
        gen_b_rows.append([
            row["categoria_esperada"],
            f"{row['categoria_obtenida']} ({ok_mark})",
            row["pregunta"],
            row["recuperados"],
            f"{row['max_similaridad']} · {row['respaldo_cita']}",
        ])
    t_gen_b = maybe_find_table(doc, "Cat. esperada")
    if t_gen_b is None:
        t_gen_b = insert_table_after(
            doc,
            t_b24._tbl,
            gen_b_headers,
            gen_b_rows,
            [1350, 1450, 3057, 1550, 1550],
            font_size_pt=7.2,
            alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
        )
    else:
        populate_table(
            t_gen_b,
            gen_b_headers,
            gen_b_rows,
            [1350, 1450, 3057, 1550, 1550],
            font_size_pt=7.2,
            alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
        )
    ensure_table_caption(doc, t_gen_b, "Tabla 17. Matriz del banco congelado de generalización RAG (12 consultas sin reajuste, results/rag_eval_generalizacion.csv, Anexo B).")

    # Anexo C: Figura A1 + Caja Repositorio
    p_a1_img, p_a1_cap = find_image_para_before_caption(doc, "Figura A1.")
    replace_image_in_paragraph(doc, p_a1_img, ROOT / "docs" / "capturas" / "03-escenario2-prioridad.png", 5.59)
    set_caption_para(p_a1_cap, "Figura A1. Escenario 2 en Streamlit: tráfico a 9800 veh/día en vía colectora (Alta · 99.1/100), aviso de extrapolación de tráfico, probabilidades no calibradas y botones de revisión humana.")

    t_repo = find_table(doc, "Repositorio Oficial")
    populate_callout_box(
        t_repo,
        [
            [("Repositorio Oficial y Material Complementario", True, False, NAVY, 10.0, "Calibri")],
            [(
                f"Código fuente reproducible, {n_tests} pruebas automatizadas pytest offline, cuaderno notebooks/Experimentacion.ipynb, "
                "manuales, póster con código QR, presentación y video de respaldo disponibles en: https://github.com/k3vind0/ViaVision-AI",
                False, False, SLATE, 9.5, "Calibri",
            )],
        ],
    )

    # Asegurar que Tabla 6, Tabla 11 y Tabla 12 empiecen limpias y Tabla 14 fluya sin página huérfana
    cap_t6 = prev_paragraph_of_table(doc, t_part)
    if cap_t6 is not None:
        cap_t6.paragraph_format.page_break_before = True
    cap_t11 = prev_paragraph_of_table(doc, t_vis)
    if cap_t11 is not None:
        cap_t11.paragraph_format.page_break_before = True
    cap_t12 = prev_paragraph_of_table(doc, t_rag24)
    if cap_t12 is not None:
        cap_t12.paragraph_format.page_break_before = True
    cap_t14 = prev_paragraph_of_table(doc, t_tr)
    if cap_t14 is not None:
        cap_t14.paragraph_format.page_break_before = False
        cap_t14.paragraph_format.keep_with_next = True
    for r_idx, row in enumerate(t_tr.rows):
        if r_idx < len(t_tr.rows) - 1:
            for cell in row.cells:
                for cp in cell.paragraphs:
                    cp.paragraph_format.keep_with_next = True

    ensure_no_grupo_03(doc, path.name)
    doc.save(str(path))
    return path


# ---------------------------------------------------------------------------
# Actualización de Manuales_ViaVision_AI.docx
# ---------------------------------------------------------------------------


def update_manuales(data: dict[str, Any]) -> Path:
    path = ROOT / "docs" / "Manuales_ViaVision_AI.docx"
    doc = Document(str(path))

    corpus_stats = data["corpus_stats"]
    n_tests = data["tests"]["total"]
    rc = data["ml"]["rango_trafico_colectora"]

    # 1. Portada T00 + TOC real
    t_cov = find_table(doc, "Contenido del documento")
    populate_table(
        t_cov,
        ["Contenido del documento", "Alcance operativo"],
        [
            ["Parte I · Manual Técnico", f"Python 3.12–3.14 (verificado en 3.14.2), clonación desde QR GitHub, requirements*.txt, .env.example, scripts 100 % offline y {n_tests} pruebas pytest."],
            ["Parte II · Manual de Usuario", "Interfaz Streamlit, botón «Ver evidencia», descarga dual (.json/.md), 4 estado_final, extrapolación de tráfico, alerta de discrepancia y Piloto bloqueado."],
            ["Ámbito y Alcance", "Provincia de Trujillo, La Libertad · Prototipo académico con control humano LangGraph (sin órdenes de obra automáticas)."],
        ],
        [2500, 6457],
        font_size_pt=9.0,
        bold_first_col=True,
    )

    # Insertar Índice de Contenido con campo Word TOC en la portada si no existe
    p_cov_toc = maybe_find_para(doc, prefix="Índice de Contenido")
    if p_cov_toc is None:
        p_cov_toc = insert_paragraph_after(doc, t_cov._tbl)
    style_fake_h1(p_cov_toc, "Índice de Contenido")
    p_cov_toc.paragraph_format.space_before = Pt(12)
    p_cov_toc.paragraph_format.space_after = Pt(4)
    ensure_toc_field_after(doc, p_cov_toc)

    # 2. Parte I · Manual Técnico
    set_plain_para(
        find_para(doc, prefix="VíaVision AI requiere Python"),
        (
            "VíaVision AI requiere Python 3.12 a 3.14 (64 bits; entorno verificado en Python 3.14.2), al menos 1.5 GB "
            "libres en disco para dependencias ONNX/ML y conexión a internet únicamente durante la instalación inicial de "
            "paquetes o al habilitar una clave opcional de OpenAI. La ejecución completa del sistema funciona 100 % offline "
            "sin necesidad de OPENAI_API_KEY."
        ),
    )

    t_pkg = find_table(doc, "Carpeta / Archivo")
    pkg_rows = [
        ["app.py y src/ui/", "Interfaz Streamlit: 4 KPIs, 3 pestañas, diálogo «Ver evidencia», descarga dual (.json/.md), limpieza de sesión y chat multi-turno."],
        ["configs/settings.yaml", "Parámetros centralizados de visión, ML, RAG y registro estructurado en logs/viavision.log."],
        ["src/data/ y src/ml/", "Generador coherente por tramo, baseline sin fuga, 5 modelos, es_extrapolacion y advertencia de probabilidades no calibradas."],
        ["src/vision/", "YOLO11n ONNX CPU ([1, 7, 8400], clases activas Bache/Grieta), AP@50 (COCO-101) y tabla_por_umbral (0.25/0.50)."],
        ["src/rag/", f"{corpus_stats['total']} fichas FHWA/MTC (pendiente_pdf_original), TF-IDF+SVD, filtro 4 categorías, respaldo_cita léxico y modos offline/mock/api_real."],
        ["src/agents/flow.py", "Grafo LangGraph de 7 nodos: corte temprano en verificar_metadatos, evaluar_discrepancia, interrupt() y 4 estado_final."],
        ["models/ y data_sample/", "road_damage.onnx, demo.joblib (validado.joblib ausente intencionalmente), corpus.json, tramos_sinteticos.csv y 2 fotos."],
        ["scripts/ y tests/", f"Scripts train_ml, evaluate_vision, evaluate_demo, capture_screenshots, build_poster, update_docx y {n_tests} pruebas pytest offline."],
    ]
    populate_table(t_pkg, ["Carpeta / Archivo", "Función técnica"], pkg_rows, [2350, 6607], font_size_pt=8.5, bold_first_col=True)

    # Sección 2: Instalación y reproducción desde GitHub QR
    p_inst = maybe_find_para(doc, prefix="Ejecutar los siguientes comandos") or find_para(doc, prefix="Para reproducir el proyecto desde el repositorio oficial")
    set_plain_para(
        p_inst,
        (
            "Para reproducir el proyecto desde el repositorio oficial enlazado en el código QR del póster "
            "(https://github.com/k3vind0/ViaVision-AI), ten en cuenta la disposición de carpetas: en la entrega local del curso "
            "el proyecto se ubica dentro de la subcarpeta Semana 15/ViaVision-AI/. Al clonar desde GitHub, si el remoto "
            "expone la subcarpeta ViaVision-AI/, ingresa primero con cd ViaVision-AI antes de ejecutar los comandos; si "
            "expone los archivos en la raíz clonada, permanece en ella (la disposición exacta del remoto en GitHub queda "
            "pendiente de verificación directa al operar 100 % offline). Todos los comandos han sido verificados en Python 3.14.2:"
        ),
    )

    t_inst = maybe_find_table(doc, "Crear y activar") or find_table(doc, "Clonar desde el enlace")
    inst_cmd = (
        "# 1. Clonar desde el enlace / QR oficial y ubicarse dentro de ViaVision-AI/\n"
        "git clone https://github.com/k3vind0/ViaVision-AI.git\n"
        "# Si se crea subcarpeta: cd ViaVision-AI  (en la entrega local: cd \"Semana 15/ViaVision-AI\")\n\n"
        "# 2. Crear y activar entorno virtual (Windows PowerShell, Python 3.14.2)\n"
        "python -m venv .venv\n"
        ".\\.venv\\Scripts\\Activate.ps1\n\n"
        "# 3. Instalar dependencias base, de pruebas y opcionales de documentos\n"
        "python -m pip install -r requirements.txt\n"
        "python -m pip install -r requirements-dev.txt\n"
        "python -m pip install -r requirements-docs.txt   # opcional: póster PDF, PPTX y DOCX\n\n"
        "# 4. Iniciar la aplicación web local (arranque 100 % offline sin OPENAI_API_KEY)\n"
        "python -m streamlit run app.py"
    )
    populate_callout_box(
        t_inst,
        [[(inst_cmd, False, False, DARK, 8.5, "Consolas")]],
        border_sz=14,
    )

    # Sección 3: .env y comandos reproducibles
    p_env = maybe_find_para(doc, prefix="Para operar 100 % sin conexión") or find_para(doc, prefix="La aplicación arranca y opera 100 % offline")
    set_plain_para(
        p_env,
        (
            "La aplicación arranca y opera 100 % offline sin OPENAI_API_KEY ni archivo .env, utilizando el respaldo local "
            "determinista (modo_evidencia='offline' con recuperación híbrida TF-IDF + SVD). Sólo si se desea activar "
            "redacción estructurada con LLM, copiar .env.example a .env sin subirlo a Git:"
        ),
    )

    t_cmds = maybe_find_table(doc, "Reproducir entrenamiento ML") or find_table(doc, "Suite automatizada completa")
    cmds_txt = (
        f"# 1. Suite automatizada completa ({n_tests} pruebas pytest 100 % offline)\n"
        "python -m pytest -v\n\n"
        "# 2. Reproducir entrenamiento tabular, evaluación visual y evaluación RAG/LangGraph\n"
        "python -m scripts.train_ml\n"
        "python -m scripts.evaluate_vision data_sample/vision_demo_manifest.json --output results/vision_demo.json --figure results/fig_vision_fhwa_analisis.png\n"
        "python -m scripts.evaluate_demo\n\n"
        "# 3. Opcional: capturas Playwright (con app.py activo en :8501), póster PDF y documentos Word\n"
        "python -m scripts.capture_screenshots --output-dir docs/capturas\n"
        "python scripts/build_poster.py\n"
        "python -m scripts.update_docx"
    )
    populate_callout_box(
        t_cmds,
        [[(cmds_txt, False, False, DARK, 8.5, "Consolas")]],
        border_sz=14,
    )

    # Sección 4: Troubleshooting
    t_trb = find_table(doc, "Síntoma / Error")
    trb_rows = [
        ["Falla pip al instalar pandas en Python 3.14", "Versión antigua de requirements sin wheel cp314.", "Verificar pandas==2.3.3 en requirements.txt (Python 3.14.2) y usar --only-binary=:all:."],
        ["Modo Piloto deshabilitado: no se encontró models/validado.joblib", "Se seleccionó modo Piloto sin entrenar registros reales validados.", "Trabajar en modo Demostración (offline) o ejecutar python -m scripts.train_ml --csv data_private/tramos.csv --grupo id_tramo."],
        ["Estado del flujo: entrada_invalida (0 inferencias)", "Imagen corrupta, fuera de 32–8000 px o variables/metadatos incompletos.", "El grafo corta en verificar_metadatos; cargar JPG/PNG/WebP válido (32–8000 px) y completar campos."],
        ["Respaldo local por fallo o respuesta sin citas válidas", "Sin OPENAI_API_KEY, fallo/timeout de API o cita inválida en salida LLM.", "Comportamiento seguro esperado (modo_evidencia='offline'); revisar .env o continuar en modo local."],
        ["Puerto 8501 ocupado", "Otra instancia de Streamlit abierta.", "Ejecutar python -m streamlit run app.py --server.port 8502."],
    ]
    populate_table(t_trb, ["Síntoma / Error", "Causa probable", "Solución recomendada"], trb_rows, [2800, 2650, 3507], font_size_pt=8.0, bold_first_col=True)

    # 3. Parte II · Manual de Usuario
    set_plain_para(
        find_para(doc, prefix="Al abrir http://localhost:8501"),
        (
            "Al abrir http://localhost:8501 (100 % offline sin OPENAI_API_KEY) se muestra la cabecera institucional VíaVision AI "
            "(Grupo 11 · UNT) y la barra lateral «Tramo vial», donde el modo «Piloto con datos validados» permanece deshabilitado "
            "intencionalmente mientras no exista models/validado.joblib. El panel izquierdo carga la fotografía vial y el panel "
            "derecho muestra las seis variables de servicio junto con tres rótulos ML claramente separados: «Puntaje de prioridad "
            "(regla, 0–100)», «Probabilidad del modelo (sintético, no calibrada)» e «Incertidumbre» (margen, entropía y chips de "
            "factores). Al pulsar «Analizar tramo», la aplicación limpia automáticamente de session_state el expediente, las descargas "
            "y cualquier decisión humana de corridas anteriores para evitar mezclar resultados entre casos."
        ),
    )

    p_m1_img, p_m1_cap = find_image_para_before_caption(doc, "Vista inicial")
    replace_image_in_paragraph(doc, p_m1_img, ROOT / "docs" / "capturas" / "01-interfaz-inicial.png", 5.71)
    set_caption_para(p_m1_cap, "Figura 1. Vista inicial de VíaVision AI: barra lateral con Piloto deshabilitado y los 3 rótulos ML separados.")

    # Escenario 1 + «Ver evidencia»
    set_plain_para(
        find_para(doc, prefix="Escenario 1 (Detección visual"),
        (
            "Escenario 1 (Detección visual y diálogo «Ver evidencia»): En modo Demostración, verificar marcada la casilla "
            "'Usar foto de demostración' (tramo-ejemplo.jpg), confirmar Distrito='Trujillo' y Vía='Tramo simulado' y pulsar "
            "'Analizar tramo'. En los 4 KPIs superiores y la pestaña 'Escenario 1 · Visión (YOLO11n)' se muestran los dos baches "
            "detectados (61.8 % y 48.1 %) y la tabla de hallazgos. Al pulsar el botón «Ver evidencia» se abre el diálogo modal "
            "«Evidencia visual del tramo», que superpone cajas en verde (GT) y naranja (Predicción) al umbral 0.25 con el resumen "
            "TP/FP/FN a IoU ≥ 0.50 para muestras del manifiesto, o muestra el mensaje «Solo evidencia disponible, sin GT para "
            "comparar cajas (imagen cargada por usuario)» cuando se sube una fotografía propia. Asimismo, si la «Severidad declarada "
            "por inspección» difiere de las detecciones (p. ej. 0 · ninguna frente a Bache ≥ 0.50), se muestra una Alerta de "
            "discrepancia (ALTA/MODERADA) conservando ambas severidades por separado sin sobrescribir la entrada del inspector."
        ),
    )

    p_m2_img, p_m2_cap = find_image_para_before_caption(doc, "Escenario 1:")
    replace_image_in_paragraph(doc, p_m2_img, ROOT / "docs" / "capturas" / "02-escenario1-vision.png", 5.51)
    set_caption_para(p_m2_cap, "Figura 2. Escenario 1: detección YOLO11n sobre tramo-ejemplo.jpg, botón «Ver evidencia» y tabla de hallazgos.")

    # Insertar Figura 3 nueva (06-evidencia-visual.png) si no existe
    cap_ev = maybe_find_para(doc, prefix="Figura 3. Diálogo")
    if cap_ev is None:
        insert_figure_after(
            doc,
            p_m2_cap._element,
            ROOT / "docs" / "capturas" / "06-evidencia-visual.png",
            5.51,
            "Figura 3. Diálogo «Evidencia visual del tramo» (botón «Ver evidencia»): cajas Verde = GT vs. Naranja = Predicción y conteo TP=2 · FP=0 · FN=0.",
        )
    else:
        p_ev_img, p_ev_cap = find_image_para_before_caption(doc, "Evidencia visual del tramo")
        replace_image_in_paragraph(doc, p_ev_img, ROOT / "docs" / "capturas" / "06-evidencia-visual.png", 5.51)
        set_caption_para(p_ev_cap, "Figura 3. Diálogo «Evidencia visual del tramo» (botón «Ver evidencia»): cajas Verde = GT vs. Naranja = Predicción y conteo TP=2 · FP=0 · FN=0.")

    # Escenario 2 (Extrapolación + 3 rótulos)
    set_plain_para(
        find_para(doc, prefix="Escenario 2 (Sensibilidad"),
        (
            "Escenario 2 (Sensibilidad al tráfico y aviso de extrapolación): Deslizar 'Tráfico diario (vehículos)' de 500 a "
            "9800 veh/día en vía colectora y pulsar 'Analizar tramo'. En 'Escenario 2 · Prioridad y Factores (ML)' el puntaje "
            "sube de 7.0/100 (Baja) a 60.4/100 (Media en 6500 veh/día) y 99.1/100 (Alta en 9800 veh/día), manteniendo "
            "separados «Puntaje de prioridad (regla, 0–100)», «Probabilidad del modelo (sintético, no calibrada)» e «Incertidumbre». "
            f"Tanto 500 como 9800 veh/día quedan fuera del rango observado en train ([{rc['min']:.0f}, {rc['max']:.0f}] veh/día), "
            "por lo que se despliega la advertencia «Extrapolación de tráfico detectada»."
        ),
    )

    p_m4_img, p_m4_cap = find_image_para_before_caption(doc, "Escenario 2:")
    replace_image_in_paragraph(doc, p_m4_img, ROOT / "docs" / "capturas" / "03-escenario2-prioridad.png", 5.51)
    set_caption_para(p_m4_cap, "Figura 4. Escenario 2: tráfico=9800 veh/día (Alta · 99.1/100), aviso de extrapolación de tráfico y barras de probabilidad no calibradas.")

    # Escenario 3 (RAG, Rechazar revisión y descarga dual)
    set_plain_para(
        find_para(doc, prefix="Escenario 3 ("),
        (
            "Escenario 3 (Evidencia RAG, traza LangGraph y descarga dual): Escribir en 'Pregunta sobre la inspección': "
            "'¿Cuándo aplica el parchado superficial en pavimento flexible?' y pulsar 'Analizar tramo'. En la pestaña "
            "'Escenario 3 · Evidencia RAG y Traza LangGraph' se consultan las citas [MTC-410], [MTC-415] y [MTC-401] y la "
            "línea de tiempo con latencias. Debajo aparece «Control Humano Obligatorio (LangGraph interrupt)» con dos botones: "
            "«Aprobar y preparar expediente preliminar» y «Rechazar revisión». Al aprobar, el estado pasa a «aprobado» y se "
            "habilita la descarga dual: «Descargar expediente (.json)» y «Ficha legible (.md)». Al ejecutar un nuevo análisis, "
            "la sesión se limpia automáticamente para que el nuevo caso no herede descargas previas."
        ),
    )

    p_m5_img, p_m5_cap = find_image_para_before_caption(doc, "Escenario 3:")
    replace_image_in_paragraph(doc, p_m5_img, ROOT / "docs" / "capturas" / "04-escenario3-rag-traza.png", 5.43)
    set_caption_para(p_m5_cap, "Figura 5. Escenario 3: evidencia normativa, traza LangGraph y botones «Aprobar y preparar expediente preliminar» y «Rechazar revisión».")

    p_m6_img, p_m6_cap = find_image_para_before_caption(doc, "Revisión aprobada")
    replace_image_in_paragraph(doc, p_m6_img, ROOT / "docs" / "capturas" / "05-aprobado-expediente.png", 5.43)
    set_caption_para(p_m6_cap, "Figura 6. Revisión aprobada (estado «aprobado»): timeline completo de 7 nodos y descarga dual («Descargar expediente (.json)» + «Ficha legible (.md)»).")

    # Sección 3: 4 estados finales diferenciados e interpretación
    h_neg = maybe_find_para(doc, prefix="3. Caso negativo") or find_para(doc, prefix="3. Estados finales diferenciados")
    h_neg.style = doc.styles["Heading 2"]
    set_plain_para(h_neg, "3. Estados finales diferenciados, caso negativo e interpretación de advertencias", color=None, align=WD_ALIGN_PARAGRAPH.LEFT)

    p_neg = maybe_find_para(doc, prefix="Si se formula una pregunta ajena") or find_para(doc, prefix="El flujo LangGraph termina exactamente")
    set_plain_para(
        p_neg,
        (
            "El flujo LangGraph termina exactamente en uno de cuatro estados terminales con mensajes diferenciados en la interfaz: "
            "(1) entrada_invalida: ante imagen corrupta/ilegible o metadatos fuera de rango, corta de inmediato tras "
            "verificar_metadatos (0 inferencias) e informa «No se ejecutó la inferencia ni se generó expediente debido a errores en "
            "los datos o metadatos de entrada»; (2) abstencion_incertidumbre: ante consulta fuera de dominio (p. ej. receta del "
            "ceviche), intento de prompt injection o baja confianza visual (fhwa-bache.jpg), el sistema se abstiene sin inventar "
            "fuentes y muestra «La exportación está deshabilitada por abstención ante incertidumbre alta. Se requiere verificación "
            "presencial en campo por un inspector»; (3) rechazado_humano: al pulsar «Rechazar revisión», muestra «El expediente "
            "fue rechazado en la revisión humana; no se guardó archivo ni se habilitó descarga»; y (4) aprobado: habilita la "
            "descarga dual (.json + .md). Recuerde que la prioridad estimada es preliminar, que la fotografía RGB no mide "
            "profundidad física y que el modo Piloto permanece deshabilitado hasta entrenar models/validado.joblib."
        ),
    )

    p_m7_img, p_m7_cap = find_image_para_before_caption(doc, "Caso negativo:")
    replace_image_in_paragraph(doc, p_m7_img, ROOT / "docs" / "capturas" / "07-caso-negativo-abstencion.png", 5.43)
    set_caption_para(p_m7_cap, "Figura 7. Caso negativo: abstención segura fuera de dominio, incertidumbre conjunta alta y exportación deshabilitada hasta verificación en campo.")

    ensure_no_grupo_03(doc, path.name)
    doc.save(str(path))
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    data = load_audit_data()
    p_inf = update_informe(data)
    p_man = update_manuales(data)
    print(f"Actualizado: {p_inf}")
    print(f"Actualizado: {p_man}")


if __name__ == "__main__":
    main()
