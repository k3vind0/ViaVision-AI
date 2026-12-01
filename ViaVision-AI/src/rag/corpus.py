"""Carga, limpieza y segmentación (chunking) con metadatos del corpus normativo."""
import json
import re

from src.config import ROOT, get_logger, load_settings

logger = get_logger(__name__)

VALID_TIPO_CONTENIDO = frozenset({"parafrasis_documental", "regla_equipo"})
VALID_VERIFICACION = frozenset({"verificado_con_pdf", "pendiente_pdf_original"})
_AUDIT_TEXT_FIELDS = ("documento", "edicion", "seccion", "pagina")


def clean_text(text: str) -> str:
    """Normaliza espacios en blanco manteniendo puntuación y citas intactas."""
    return re.sub(r"\s+", " ", text).strip()


def normalize_record_metadata(rec: dict) -> dict:
    """Normaliza y expone los campos de auditoría documental preservando compatibilidad."""
    meta = {k: v for k, v in rec.items() if k not in {"id", "texto"}}
    for field in _AUDIT_TEXT_FIELDS:
        raw_val = meta.get(field)
        val = str(raw_val).strip() if raw_val is not None else ""
        meta[field] = val or "pendiente"

    tipo = str(meta.get("tipo_contenido") or "").strip()
    if tipo not in VALID_TIPO_CONTENIDO:
        if tipo:
            logger.warning("tipo_contenido no reconocido (%r) en ficha %r; usando 'parafrasis_documental'", tipo, rec.get("id"))
        tipo = "parafrasis_documental"
    meta["tipo_contenido"] = tipo

    verif = str(meta.get("verificacion") or "").strip()
    if verif not in VALID_VERIFICACION:
        if verif:
            logger.warning("verificacion no reconocida (%r) en ficha %r; usando 'pendiente_pdf_original'", verif, rec.get("id"))
        verif = "pendiente_pdf_original"
    meta["verificacion"] = verif
    return meta


def chunk_document(
    text: str,
    doc_id: str,
    metadata: dict,
    max_chars: int = 450,
    overlap: int = 60,
) -> list[dict]:
    """Segmenta un documento en fragmentos trazables con identificador y metadatos de auditoría."""
    cleaned = clean_text(text)
    normalized_meta = normalize_record_metadata({"id": doc_id, "texto": cleaned, **metadata})
    if len(cleaned) <= max_chars:
        return [{**normalized_meta, "id": doc_id, "chunk_id": f"{doc_id}#c0", "texto": cleaned}]

    chunks = []
    start = 0
    idx = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + max_chars)
        piece = cleaned[start:end].strip()
        chunks.append(
            {
                **normalized_meta,
                "id": doc_id,
                "chunk_id": f"{doc_id}#c{idx}",
                "texto": piece,
            }
        )
        if end >= len(cleaned):
            break
        start = max(start + 1, end - overlap)
        idx += 1
    return chunks


def load_corpus() -> list[dict]:
    """Carga el corpus JSON curado y aplica segmentación con trazabilidad documental."""
    cfg = load_settings().get("rag", {})
    corpus_path = ROOT / cfg.get("corpus_path", "data_sample/corpus.json")
    raw_records = json.loads(corpus_path.read_text(encoding="utf-8"))
    chunks: list[dict] = []
    for rec in raw_records:
        meta = normalize_record_metadata(rec)
        chunks.extend(chunk_document(rec["texto"], rec["id"], meta))
    logger.info("Corpus cargado: %d fichas -> %d fragmentos", len(raw_records), len(chunks))
    return chunks
