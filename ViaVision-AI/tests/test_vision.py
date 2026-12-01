"""Pruebas del módulo de visión computacional y evaluación por manifiesto."""
import pytest

from src.config import ROOT
from src.vision.detector import detectar_danos
from src.vision.evaluator import _score_predictions, evaluate_manifest, tabla_por_umbral


def test_yolo_demo_and_fhwa_error_case():
    demo_raw = (ROOT / "data_sample" / "tramo-ejemplo.jpg").read_bytes()
    res_demo = detectar_danos(demo_raw)
    assert res_demo["estado"] == "evaluada"
    assert len(res_demo["danos"]) == 2
    assert all(d["clase"] == "Bache" for d in res_demo["danos"])

    fhwa_raw = (ROOT / "data_sample" / "fhwa-bache.jpg").read_bytes()
    res_fhwa = detectar_danos(fhwa_raw)
    assert res_fhwa["estado"] == "evaluada"
    assert res_fhwa["danos"][0]["clase"] == "Grieta"
    assert res_fhwa["incertidumbre_visual"] in {"media", "alta"}


def test_evaluate_vision_manifest_without_writing_repo():
    manifest = ROOT / "data_sample" / "vision_demo_manifest.json"
    report = evaluate_manifest(manifest)

    assert report["dataset"]["tipo"] == "demostración"
    assert report["dataset"]["n_imagenes"] == 2
    assert report["dataset"]["validez_estadistica"] is False

    ap_info = report["ap_por_clase"]
    assert ap_info["confianza_ranking"] == 0.01
    assert ap_info["clases"]["Bache"] == pytest.approx(0.8653)
    assert ap_info["clases"]["Grieta"] is None

    assert "puntos_operativos" in report
    assert "comparativa_modelos" not in report
    assert (
        report["puntos_operativos"]["heuristica_contraste_sin_entrenamiento"]["etiqueta"]
        == "heurística de contraste sin entrenamiento"
    )

    tabla = report["tabla_por_umbral"]
    micro_025 = next(r for r in tabla if r["umbral"] == 0.25 and r["clase"] == "micro_global")
    assert (micro_025["tp"], micro_025["fp"], micro_025["fn"]) == (2, 1, 1)

    grieta_050 = next(r for r in tabla if r["umbral"] == 0.50 and r["clase"] == "Grieta")
    assert grieta_050["estado"] == "sin_positivos_evaluables"
    assert grieta_050["precision"] is None
    assert grieta_050["recall"] is None

    assert "brechas_vs_guia" in report
    assert len(report["detalle_por_imagen"]) == 2
    assert "diagnostico" in report["detalle_por_imagen"][1]


def test_ap_ranking_differs_from_operational_recall():
    """Verifica con un caso sintético que AP@50 (COCO-101) difiere del recall operativo.

    Ranking (1 clase, 2 cajas GT):
      - score 0.9 (TP, IoU=1.0) -> R=0.5, P=1.0
      - score 0.3 (FP, IoU=0.0) -> R=0.5, P=0.5
      - score 0.1 (TP, IoU=1.0) -> R=1.0, P=2/3
    En COCO-101 (101 puntos de recall np.linspace(0, 1, 101)):
      51 puntos en [0.00..0.50] toman P=1.0 y 50 puntos en [0.51..1.00] toman P=2/3
      -> (51 * 1.0 + 50 * 2/3) / 101 = 253 / 303 ≈ 0.8350 (vs 0.8333 en VOC all-point).
    A umbral operativo 0.25 solo pasan 0.9 (TP) y 0.3 (FP): TP=1, FP=1, FN=1, recall=0.5, precision=0.5.
    """
    frames = [
        {
            "imagen": "sintetica.jpg",
            "calle": "Calle prueba",
            "recorrido": "r-test",
            "cajas": [
                {"clase": "Bache", "caja": [0, 0, 100, 100]},
                {"clase": "Bache", "caja": [200, 200, 300, 300]},
            ],
        }
    ]
    preds_by_frame = [
        [
            {"clase": "Bache", "caja": [0, 0, 100, 100], "confianza": 0.9},
            {"clase": "Bache", "caja": [400, 400, 450, 450], "confianza": 0.3},
            {"clase": "Bache", "caja": [200, 200, 300, 300], "confianza": 0.1},
        ]
    ]

    scored = _score_predictions(frames, preds_by_frame, conf_eval=0.25)
    ap_bache = scored["ap50"]["Bache"]
    assert ap_bache == pytest.approx(round((51 * 1.0 + 50 * (2 / 3)) / 101, 4))

    rows = tabla_por_umbral(frames, preds_by_frame, umbrales=(0.25,), iou_umbral=0.5)
    bache_row = next(r for r in rows if r["clase"] == "Bache")
    assert bache_row["soporte_gt"] == 2
    assert bache_row["tp"] == 1
    assert bache_row["fp"] == 1
    assert bache_row["fn"] == 1
    assert bache_row["recall"] == pytest.approx(0.5)
    assert bache_row["precision"] == pytest.approx(0.5)
    assert bache_row["estado"] == "evaluado"
    assert ap_bache != bache_row["recall"]


def test_tabla_por_umbral_sin_positivos_evaluables_y_solo_falsos_positivos():
    frames = [
        {
            "imagen": "sin_gt.jpg",
            "calle": "Calle vacia",
            "recorrido": "r-empty",
            "cajas": [],
        }
    ]
    preds_by_frame = [
        [
            {"clase": "Grieta", "caja": [10, 10, 80, 80], "confianza": 0.30},
        ]
    ]

    rows = tabla_por_umbral(
        frames,
        preds_by_frame,
        umbrales=(0.25, 0.50),
        iou_umbral=0.5,
        clases=["Bache", "Grieta"],
    )

    bache_025 = next(r for r in rows if r["umbral"] == 0.25 and r["clase"] == "Bache")
    assert bache_025["estado"] == "sin_positivos_evaluables"
    assert bache_025["precision"] is None
    assert bache_025["recall"] is None

    grieta_025 = next(r for r in rows if r["umbral"] == 0.25 and r["clase"] == "Grieta")
    assert grieta_025["estado"] == "solo_falsos_positivos"
    assert grieta_025["fp"] == 1
    assert grieta_025["precision"] == pytest.approx(0.0)
    assert grieta_025["recall"] is None

    grieta_050 = next(r for r in rows if r["umbral"] == 0.50 and r["clase"] == "Grieta")
    assert grieta_050["estado"] == "sin_positivos_evaluables"
    assert grieta_050["fp"] == 0
    assert grieta_050["precision"] is None
    assert grieta_050["recall"] is None

    micro_050 = next(r for r in rows if r["umbral"] == 0.50 and r["clase"] == "micro_global")
    assert micro_050["estado"] == "sin_positivos_evaluables"
    assert micro_050["precision"] is None
    assert micro_050["recall"] is None

    # Caso con GT > 0 y cero predicciones sobre umbral (tp + fp == 0)
    frames_gt = [
        {
            "imagen": "con_gt.jpg",
            "calle": "Calle con bache",
            "recorrido": "r-gt",
            "cajas": [{"clase": "Bache", "caja": [10, 10, 80, 80]}],
        }
    ]
    rows_gt = tabla_por_umbral(frames_gt, [[]], umbrales=(0.25,), iou_umbral=0.5)
    bache_gt = next(r for r in rows_gt if r["clase"] == "Bache")
    assert bache_gt["estado"] == "evaluado"
    assert (bache_gt["tp"], bache_gt["fp"], bache_gt["fn"]) == (0, 0, 1)
    assert bache_gt["recall"] == pytest.approx(0.0)
    assert bache_gt["precision"] is None
