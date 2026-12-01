"""Evaluación cuantitativa por calle/recorrido y análisis de errores visuales."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import get_logger
from src.vision.detector import (
    LABELS,
    detectar_danos,
    draw_comparison_boxes,
    inspect_model_classes,
    iou,
    read_image,
)

logger = get_logger(__name__)

AP_METHOD_LABEL = "COCO-101 (interpolación en 101 puntos de recall: np.linspace(0, 1, 101))"


def _contrast_baseline(raw: bytes) -> list[dict]:
    """Heurística de contraste sin entrenamiento (umbral oscuro local; no es un modelo entrenado)."""
    img = read_image(raw).convert("L")
    arr = np.asarray(img, dtype=np.float32)
    threshold = max(20.0, float(np.mean(arr) - 2.0 * np.std(arr)))
    mask = arr < threshold
    if mask.sum() < 80:
        return []
    ys, xs = np.where(mask)
    box = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    if box[2] <= box[0] or box[3] <= box[1]:
        return []
    return [{"clase": "Bache", "caja": box, "confianza": 0.30}]


def _index_boxes(
    frames: list[dict],
    preds_by_frame: list[list[dict]],
) -> tuple[dict[str, dict[int, list[list[int]]]], dict[str, list[tuple[int, dict]]]]:
    actual: dict[str, dict[int, list[list[int]]]] = {}
    predictions: dict[str, list[tuple[int, dict]]] = {}
    for i, frame in enumerate(frames):
        for box in frame["cajas"]:
            actual.setdefault(box["clase"], {}).setdefault(i, []).append(box["caja"])
        for item in preds_by_frame[i]:
            predictions.setdefault(item["clase"], []).append((i, item))
    return actual, predictions


def _greedy_match_flags(
    gt_by_frame: dict[int, list[list[int]]],
    sorted_preds: list[tuple[int, dict]],
    iou_thr: float = 0.5,
) -> list[int]:
    """Empareja predicciones ordenadas por confianza descendente contra cajas GT no usadas."""
    used: set[tuple[int, int]] = set()
    flags: list[int] = []
    for frame_idx, item in sorted_preds:
        overlaps = [
            (iou(item["caja"], gt_box), box_idx)
            for box_idx, gt_box in enumerate(gt_by_frame.get(frame_idx, []))
            if (frame_idx, box_idx) not in used
        ]
        best_iou, best_idx = max(overlaps, default=(0.0, -1))
        matched = best_iou >= iou_thr
        if matched:
            used.add((frame_idx, best_idx))
        flags.append(int(matched))
    return flags


def _format_threshold_row(
    umbral: float,
    clase: str,
    soporte_gt: int,
    tp: int,
    fp: int,
    fn: int,
) -> dict:
    if soporte_gt == 0 and fp == 0:
        estado = "sin_positivos_evaluables"
        precision = None
        recall = None
    elif soporte_gt == 0 and fp > 0:
        estado = "solo_falsos_positivos"
        precision = 0.0
        recall = None
    else:
        estado = "evaluado"
        precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
        recall = round(tp / soporte_gt, 4)
    return {
        "umbral": float(umbral),
        "clase": clase,
        "soporte_gt": int(soporte_gt),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": precision,
        "recall": recall,
        "estado": estado,
    }


def tabla_por_umbral(
    frames: list[dict],
    preds_by_frame: list[list[dict]],
    umbrales: tuple[float, ...] | list[float] = (0.25, 0.50),
    iou_umbral: float = 0.5,
    clases: list[str] | tuple[str, ...] | None = None,
) -> list[dict]:
    """Construye métricas operativas por umbral, clase y agregado micro_global.

    Reglas de estado y métricas indefinidas:
    - ``sin_positivos_evaluables``: ``soporte_gt == 0`` y ``fp == 0`` -> ``precision=None``, ``recall=None``.
    - ``solo_falsos_positivos``: ``soporte_gt == 0`` y ``fp > 0`` -> ``precision=0.0``, ``recall=None``.
    - ``evaluado``: ``soporte_gt > 0`` -> ``recall = tp / soporte_gt``; si ``tp + fp == 0``,
      ``precision = None`` (sin predicciones sobre el umbral; nunca se reporta ``0`` cuando falta soporte).
    """
    if len(frames) != len(preds_by_frame):
        raise ValueError("frames y preds_by_frame deben tener la misma longitud.")

    actual, predictions = _index_boxes(frames, preds_by_frame)
    if clases is None:
        class_list = sorted(set(actual) | set(predictions))
    else:
        extra = sorted((set(actual) | set(predictions)) - set(clases))
        class_list = list(dict.fromkeys([*clases, *extra]))

    rows: list[dict] = []
    for thr in umbrales:
        class_rows: list[dict] = []
        for label in class_list:
            gt_by_frame = actual.get(label, {})
            gt_count = sum(map(len, gt_by_frame.values()))
            filtered = [
                entry for entry in predictions.get(label, []) if entry[1]["confianza"] >= thr
            ]
            sorted_preds = sorted(filtered, key=lambda entry: entry[1]["confianza"], reverse=True)
            flags = _greedy_match_flags(gt_by_frame, sorted_preds, iou_thr=iou_umbral)
            tp = sum(flags)
            fp = len(flags) - tp
            fn = gt_count - tp
            class_rows.append(
                _format_threshold_row(
                    umbral=float(thr),
                    clase=label,
                    soporte_gt=gt_count,
                    tp=tp,
                    fp=fp,
                    fn=fn,
                )
            )
        rows.extend(class_rows)
        gt_total = sum(r["soporte_gt"] for r in class_rows)
        tp_total = sum(r["tp"] for r in class_rows)
        fp_total = sum(r["fp"] for r in class_rows)
        fn_total = sum(r["fn"] for r in class_rows)
        rows.append(
            _format_threshold_row(
                umbral=float(thr),
                clase="micro_global",
                soporte_gt=gt_total,
                tp=tp_total,
                fp=fp_total,
                fn=fn_total,
            )
        )
    return rows


def _false_alarms_by_recorrido(
    frames: list[dict],
    preds_by_frame: list[list[dict]],
    conf_eval: float,
    iou_thr: float = 0.5,
) -> dict[str, int]:
    actual, predictions = _index_boxes(frames, preds_by_frame)
    false_alarms = {f["recorrido"]: 0 for f in frames}
    for label in sorted(set(actual) | set(predictions)):
        gt_by_frame = actual.get(label, {})
        filtered = [entry for entry in predictions.get(label, []) if entry[1]["confianza"] >= conf_eval]
        sorted_preds = sorted(filtered, key=lambda entry: entry[1]["confianza"], reverse=True)
        flags = _greedy_match_flags(gt_by_frame, sorted_preds, iou_thr=iou_thr)
        for (frame_idx, _), flag in zip(sorted_preds, flags):
            if not flag:
                false_alarms[frames[frame_idx]["recorrido"]] += 1
    return false_alarms


def _score_predictions(frames: list[dict], preds_by_frame: list[list[dict]], conf_eval: float) -> dict:
    """Calcula AP@50 (COCO-101) sobre el ranking completo y métricas operativas en ``conf_eval``.

    Alcance del AP@50:
    - Usa interpolación de 101 puntos de recall (``np.linspace(0, 1, 101)``, criterio COCO-101)
      con umbral ``IoU >= 0.5`` sobre **todas** las detecciones incluidas en ``preds_by_frame``
      (en ``evaluate_manifest``, todas las detecciones con ``confianza >= 0.01``).
    - El AP@50 mide la calidad del ranking global de confianza (incluyendo cajas bajo el umbral
      operativo), y **NO** equivale al recall ni a la precisión en el punto operativo ``conf_eval``.
    """
    actual, predictions = _index_boxes(frames, preds_by_frame)

    aps: dict[str, float] = {}
    recall: dict[str, float] = {}
    precision: dict[str, float] = {}
    false_alarms = {f["recorrido"]: 0 for f in frames}

    for label in sorted(set(actual) | set(predictions)):
        gt = actual.get(label, {})
        count = sum(map(len, gt.values()))
        sorted_preds = sorted(
            predictions.get(label, []),
            key=lambda entry: entry[1]["confianza"],
            reverse=True,
        )
        flags = _greedy_match_flags(gt, sorted_preds, iou_thr=0.5)
        selected: list[int] = []
        for (frame_idx, item), flag in zip(sorted_preds, flags):
            if item["confianza"] >= conf_eval:
                selected.append(flag)
                false_alarms[frames[frame_idx]["recorrido"]] += int(not flag)
        if count:
            tps = np.cumsum(flags)
            recalls = tps / count
            prec = tps / np.arange(1, len(flags) + 1)
            aps[label] = round(
                float(np.mean([max(prec[recalls >= r], default=0.0) for r in np.linspace(0, 1, 101)])),
                4,
            )
            recall[label] = round(sum(selected) / count, 4)
            precision[label] = round((sum(selected) / len(selected)) if selected else 0.0, 4)

    return {
        "mAP50": round(float(np.mean(list(aps.values()))), 4) if aps else None,
        "ap50": aps,
        "recall": recall,
        "precision": precision,
        "falsas_alarmas_por_recorrido": false_alarms,
    }


def _save_case_study_figure(frames: list[dict], manifest_dir: Path, figure_path: Path) -> None:
    fig, axes = plt.subplots(1, len(frames), figsize=(5.5 * len(frames), 4.2))
    if len(frames) == 1:
        axes = [axes]
    for ax, frame in zip(axes, frames):
        raw = (manifest_dir / frame["imagen"]).read_bytes()
        pred = detectar_danos(raw, confidence=0.25)["danos"]
        annotated = draw_comparison_boxes(raw, frame["cajas"], pred)
        ax.imshow(annotated)
        ax.set_title(
            f"{frame['imagen']}\n(calle: {frame['calle']} | {len(pred)} pred / {len(frame['cajas'])} GT)",
            fontsize=9,
        )
        ax.axis("off")
    fig.suptitle("Evaluación visual: Ground Truth (verde) vs YOLO11n (cian=Bache, rojo=Grieta)", fontsize=10)
    fig.tight_layout()
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)


def evaluate_manifest(
    manifest_path: Path,
    output_json: Path | None = None,
    figure_path: Path | None = None,
) -> dict:
    """Evalúa detecciones contra cajas verificadas de un manifiesto JSON."""
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        frames = payload.get("muestras", [])
        scope_note = payload.get("alcance", "evaluación por manifiesto")
    else:
        frames = payload
        scope_note = "evaluación por manifiesto"

    if not frames or any(not f.get("calle") or not f.get("recorrido") for f in frames):
        raise ValueError("Cada foto debe tener calle y recorrido identificados.")
    if len({f["imagen"] for f in frames}) != len(frames):
        raise ValueError("Hay entradas de imagen repetidas.")

    preds_yolo_low: list[list[dict]] = []
    preds_baseline: list[list[dict]] = []
    image_details: list[dict] = []

    for frame in frames:
        raw = (manifest_path.parent / frame["imagen"]).read_bytes()
        res_low = detectar_danos(raw, confidence=0.01)
        if res_low["estado"].startswith("no evaluable"):
            raise ValueError(res_low["estado"])
        all_preds = res_low["danos"]
        p25 = [p for p in all_preds if p["confianza"] >= 0.25]
        p50 = [p for p in all_preds if p["confianza"] >= 0.50]
        p_base = _contrast_baseline(raw)

        preds_yolo_low.append(all_preds)
        preds_baseline.append(p_base)

        gt_boxes = frame["cajas"]
        best_ious = []
        for g in gt_boxes:
            same_cls_025 = [iou(g["caja"], p["caja"]) for p in p25 if p["clase"] == g["clase"]]
            any_cls_025 = [iou(g["caja"], p["caja"]) for p in p25]
            same_cls_001 = [iou(g["caja"], p["caja"]) for p in all_preds if p["clase"] == g["clase"]]
            best_ious.append(
                {
                    "gt_clase": g["clase"],
                    "gt_caja": g["caja"],
                    "mejor_iou_misma_clase_025": round(max(same_cls_025, default=0.0), 4),
                    "mejor_iou_cualquier_clase_025": round(max(any_cls_025, default=0.0), 4),
                    "mejor_iou_misma_clase_001": round(max(same_cls_001, default=0.0), 4),
                }
            )
        detail = {
            "imagen": frame["imagen"],
            "calle": frame["calle"],
            "recorrido": frame["recorrido"],
            "procedencia": frame.get("procedencia", "no documentado en el repositorio; pendiente de confirmar por el equipo"),
            "metodo_anotacion_cajas": frame.get(
                "metodo_anotacion_cajas",
                "no documentado en el repositorio; pendiente de confirmar por el equipo",
            ),
            "gt_count": len(gt_boxes),
            "predicciones_025": p25,
            "predicciones_050": p50,
            "iou_por_gt": best_ious,
            "nota_caso": frame.get("nota", ""),
        }
        if "diagnostico" in frame:
            detail["diagnostico"] = frame["diagnostico"]
        image_details.append(detail)

    eval_ap = _score_predictions(frames, preds_yolo_low, conf_eval=0.25)
    actual, predictions = _index_boxes(frames, preds_yolo_low)
    ap_clases = {
        label: eval_ap["ap50"].get(label, None)
        for label in sorted(set(actual) | set(predictions))
    }

    umbrales_eval = (0.25, 0.50)
    tabla_umbrales = tabla_por_umbral(frames, preds_yolo_low, umbrales=umbrales_eval, iou_umbral=0.5)
    tabla_heuristica = tabla_por_umbral(frames, preds_baseline, umbrales=(0.25,), iou_umbral=0.5)

    model_info = inspect_model_classes()
    active_classes = model_info.get("clases_activas") or ["Bache", "Grieta"]
    onnx_names = model_info.get("clases_originales_onnx") or ["Pothole", "Crack", "Manhole"]

    puntos_umbrales = {}
    for thr in umbrales_eval:
        thr_key = f"{thr:.2f}"
        micro = next(r for r in tabla_umbrales if r["umbral"] == thr and r["clase"] == "micro_global")
        puntos_umbrales[thr_key] = {
            "umbral_confianza": thr,
            "iou_umbral": 0.5,
            "micro_global": micro,
            "falsas_alarmas_por_recorrido": _false_alarms_by_recorrido(frames, preds_yolo_low, conf_eval=thr),
        }

    if figure_path is not None:
        _save_case_study_figure(frames, manifest_path.parent, figure_path)

    report = {
        "alcance": scope_note,
        "dataset": {
            "tipo": "demostración",
            "n_imagenes": len(frames),
            "imagenes": [f["imagen"] for f in frames],
            "validez_estadistica": False,
            "nota": (
                "Conjunto de demostración sin validez estadística ni independencia de campo "
                "(2 imágenes ilustrativas; no sustituye un conjunto anotado independiente por calle/recorrido)."
            ),
        },
        "ap_por_clase": {
            "confianza_ranking": 0.01,
            "iou_umbral": 0.5,
            "metodo": AP_METHOD_LABEL,
            "mAP50": eval_ap["mAP50"],
            "clases": ap_clases,
            "nota_alcance": (
                "El AP@50 mide la calidad del ranking sobre todas las detecciones >= 0.01 "
                "(incluyendo cajas descartadas en el punto operativo, como Bache=0.1635 en fhwa-bache.jpg), "
                "y NO es el recall ni la precisión del punto operativo."
            ),
        },
        "tabla_por_umbral": tabla_umbrales,
        "puntos_operativos": {
            "modelo": f"YOLO11n ONNX ({model_info.get('artefacto', 'models/road_damage.onnx')})",
            "nota": (
                "Los umbrales 0.25 y 0.50 corresponden a dos puntos operativos del mismo modelo YOLO11n ONNX "
                "y NO a dos modelos entrenados distintos."
            ),
            "umbrales": puntos_umbrales,
            "heuristica_contraste_sin_entrenamiento": {
                "etiqueta": "heurística de contraste sin entrenamiento",
                "funcion": "_contrast_baseline",
                "nota": (
                    "Heurística determinista sin entrenamiento basada en contraste oscuro local "
                    "(umbral media - 2*std, confianza fija 0.30); no constituye una CNN baseline entrenada."
                ),
                "tabla": tabla_heuristica,
                "falsas_alarmas_por_recorrido": _false_alarms_by_recorrido(frames, preds_baseline, conf_eval=0.25),
            },
        },
        "brechas_vs_guia": {
            "clases_reales_onnx": {
                **model_info,
                "labels_4_clases_en_detector_py": LABELS,
            },
            "brechas": [
                {
                    "id": "falta_cnn_baseline_entrenada",
                    "descripcion": (
                        "No se entrenó una CNN baseline propia ni se reentrenó el detector; "
                        "solo se evalúa el modelo externo YOLO11n ONNX y una heurística de contraste sin entrenamiento."
                    ),
                },
                {
                    "id": "falta_subtipos_de_grieta",
                    "descripcion": (
                        f"El artefacto ONNX real solo exporta clases {onnx_names} mapeadas a "
                        f"{model_info.get('clases_mapeadas_detector', ['Bache', 'Grieta', 'Tapa de registro'])} "
                        f"(clases activas tras exclusión: {active_classes}). No distingue subtipos de grieta "
                        f"como los definidos en detector.LABELS ({LABELS}), que solo aplican a una salida de 4 clases "
                        "(shape[0] == 8) no presente en models/road_damage.onnx."
                    ),
                },
                {
                    "id": "falta_split_por_calle_recorrido",
                    "descripcion": (
                        "No existe partición train/val/test agrupada por calle o recorrido sobre datos de campo; "
                        "el manifiesto actual solo reúne 2 imágenes de demostración."
                    ),
                },
            ],
        },
        "detalle_por_imagen": image_details,
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(
        "Evaluación visual finalizada: imagenes=%d mAP50=%s",
        len(frames),
        report["ap_por_clase"]["mAP50"],
    )
    return report
