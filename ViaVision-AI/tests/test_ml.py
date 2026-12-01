"""Pruebas del módulo ML tabular: coherencia intra-tramo, sin fugas, rangos e incertidumbre."""
import json

import pandas as pd
import pytest
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from src.config import ROOT, load_settings
from src.data.synthetic import generate_synthetic_tramos, validate_tabular_frame
from src.ml.baseline import SeverityTrafficRuleBaseline
from src.ml.priority import (
    FEATURES,
    calcular_prioridad,
    es_extrapolacion,
    obtener_rango_trafico_train,
)
import src.ml.priority as ml_priority
import src.ml.train as ml_train


def test_synthetic_intra_tramo_consistency():
    df = generate_synthetic_tramos()
    assert len(df) == 360
    assert df["id_tramo"].nunique() == 120
    # Cada tramo mantiene un único tipo_via
    per_tramo_road = df.groupby("id_tramo")["tipo_via"].nunique()
    assert (per_tramo_road == 1).all()
    # La antigüedad progresa de forma monotónica no decreciente dentro de cada tramo
    for _, grp in df.groupby("id_tramo"):
        assert grp["antiguedad_anios"].is_monotonic_increasing


def test_baseline_rule_learns_thresholds_without_leakage():
    df = generate_synthetic_tramos()
    base = SeverityTrafficRuleBaseline().fit(df.drop(columns=["prioridad_validada"]), df["prioridad_validada"])
    preds = base.predict(df)
    probs = base.predict_proba(df)
    assert len(preds) == len(df)
    assert probs.shape == (len(df), 3)
    assert set(preds).issubset({"baja", "media", "alta"})

    # Ajustar sobre train no debe coincidir con percentiles contaminados por tráfico extremo externo
    cfg = load_settings()["ml"]
    tr_idx, _ = next(
        GroupShuffleSplit(test_size=cfg["test_size"], random_state=cfg["seed"]).split(
            df[FEATURES], df["prioridad_validada"], df["id_tramo"]
        )
    )
    train_only = SeverityTrafficRuleBaseline().fit(df.iloc[tr_idx][FEATURES])
    contaminated = df.iloc[tr_idx][FEATURES].copy()
    contaminated.iloc[:20, contaminated.columns.get_loc("trafico_diario")] = 100000
    leaky = SeverityTrafficRuleBaseline().fit(contaminated)
    assert (train_only.q33_, train_only.q67_) != (leaky.q33_, leaky.q67_)


def test_holdout_and_cv_folds_disjoint_by_id_tramo():
    cfg = load_settings()["ml"]
    df = validate_tabular_frame(generate_synthetic_tramos(), "id_tramo")
    x, y, groups = df[FEATURES], df["prioridad_validada"], df["id_tramo"]

    splitter = GroupShuffleSplit(test_size=cfg["test_size"], random_state=cfg["seed"])
    train_rows, test_rows = next(splitter.split(x, y, groups))
    train_tramos = set(groups.iloc[train_rows])
    test_tramos = set(groups.iloc[test_rows])

    assert train_tramos.isdisjoint(test_tramos)
    assert len(train_tramos) + len(test_tramos) == df["id_tramo"].nunique()

    cv = StratifiedGroupKFold(n_splits=cfg["cv_splits"], shuffle=True, random_state=cfg["seed"])
    x_train, y_train, g_train = x.iloc[train_rows], y.iloc[train_rows], groups.iloc[train_rows]
    seen_val_tramos: set[str] = set()
    for fold_idx, (f_tr, f_va) in enumerate(cv.split(x_train, y_train, g_train), start=1):
        tr_fold_tramos = set(g_train.iloc[f_tr])
        va_fold_tramos = set(g_train.iloc[f_va])
        assert tr_fold_tramos.isdisjoint(va_fold_tramos), f"Solapamiento en fold {fold_idx}"
        assert tr_fold_tramos | va_fold_tramos == train_tramos
        assert seen_val_tramos.isdisjoint(va_fold_tramos)
        seen_val_tramos |= va_fold_tramos
    assert seen_val_tramos == train_tramos

    split_path = ROOT / "results" / "split_demo.csv"
    if split_path.is_file():
        split_df = pd.read_csv(split_path)
        csv_train = set(split_df.loc[split_df["particion"] == "train", "id_tramo"])
        csv_test = set(split_df.loc[split_df["particion"] == "test", "id_tramo"])
        assert csv_train == train_tramos
        assert csv_test == test_tramos
        assert csv_train.isdisjoint(csv_test)


def test_train_priority_models_enriched_outputs_without_leakage(tmp_path, monkeypatch):
    monkeypatch.setattr(ml_train, "ROOT", tmp_path)
    monkeypatch.setattr(ml_priority, "ROOT", tmp_path)
    ml_priority._load_json_cached.cache_clear()

    df = generate_synthetic_tramos()
    report = ml_train.train_priority_models(df, demo=True, group="id_tramo")

    assert (tmp_path / "models" / "demo.joblib").is_file()
    assert not (tmp_path / "models" / "validado.joblib").exists()
    assert (tmp_path / "results" / "split_demo.csv").is_file()

    # Verificar metodología y particiones en ml_demo.json
    saved_json = json.loads((tmp_path / "results" / "ml_demo.json").read_text(encoding="utf-8"))
    assert "metodologia" in saved_json
    assert "explicacion_mae_ordinal" in saved_json["metodologia"]
    assert saved_json["metodologia"]["particion_holdout"]["tramos_disjuntos_verificados"] is True
    assert saved_json["metodologia"]["validacion_cruzada"]["tramos_disjuntos_por_fold_verificados"] is True

    parts = saved_json["particiones"]
    assert parts["train"]["n_obs"] == 270 and parts["train"]["n_tramos"] == 90
    assert parts["test"]["n_obs"] == 90 and parts["test"]["n_tramos"] == 30
    assert len(parts["cv_folds"]) == 4
    assert sum(f["validacion"]["n_obs"] for f in parts["cv_folds"]) == 270
    assert sum(f["validacion"]["n_tramos"] for f in parts["cv_folds"]) == 90

    # Verificar tabla comparativa CSV
    comp_df = pd.read_csv(tmp_path / "results" / "ml_tabla_comparativa.csv")
    for col in [
        "modelo",
        "macro_f1",
        "recall_alta",
        "mae_ordinal",
        "n_obs_train",
        "n_tramos_train",
        "n_obs_test",
        "n_tramos_test",
        "soporte_test_baja",
        "soporte_test_media",
        "soporte_test_alta",
    ]:
        assert col in comp_df.columns
    assert (comp_df["n_obs_train"] == 270).all()
    assert (comp_df["n_tramos_test"] == 30).all()

    # Verificar subgrupos CSV con clases_soporte_cero y macro_f1_clases_presentes
    sub_df = pd.read_csv(tmp_path / "results" / "ml_subgrupos.csv", keep_default_na=False)
    assert {"macro_f1", "clases_soporte_cero", "macro_f1_clases_presentes"}.issubset(sub_df.columns)
    for _, row in sub_df.iterrows():
        if row["clases_soporte_cero"]:
            assert row["macro_f1_clases_presentes"] > row["macro_f1"]
        else:
            assert row["macro_f1_clases_presentes"] == row["macro_f1"]

    # Verificar rango de tráfico en vía colectora sobre train
    colectora = saved_json["rango_trafico_colectora"]
    assert colectora["particion"] == "train"
    assert colectora["evaluacion_valores"]["500"]["clasificacion"] == "extrapolacion"
    assert colectora["evaluacion_valores"]["9800"]["clasificacion"] == "extrapolacion"
    assert report["modelo"] == "regresion_logistica"

    # Verificar que es_extrapolacion consume los rangos recién guardados en tmp_path
    assert es_extrapolacion("colectora", 500) is True
    assert es_extrapolacion("colectora", 6500) is False
    assert es_extrapolacion("colectora", 9800) is True


def test_es_extrapolacion_bounds_and_validation():
    rango_col = obtener_rango_trafico_train("colectora", modo_demo=True)
    assert rango_col is not None
    assert set(["min", "p5", "p50", "p95", "max"]).issubset(rango_col.keys())

    assert es_extrapolacion("colectora", 500) is True
    assert es_extrapolacion("colectora", 6500) is False
    assert es_extrapolacion("colectora", 9800) is True
    assert es_extrapolacion("colectora", rango_col["min"]) is False
    assert es_extrapolacion("colectora", rango_col["max"]) is False
    assert es_extrapolacion("colectora", rango_col["min"] - 1) is True
    assert es_extrapolacion("colectora", rango_col["max"] + 1) is True
    assert es_extrapolacion("colectora", rango_col["min"], usar_percentiles=True) is True

    assert es_extrapolacion("local", 500) is False
    assert es_extrapolacion("arterial", 9800) is False
    assert es_extrapolacion("colectora", 500, modo_demo=False) is False

    with pytest.raises(ValueError):
        es_extrapolacion("autopista", 1000)
    with pytest.raises(ValueError):
        es_extrapolacion("colectora", float("nan"))


def test_calcular_prioridad_ranges_and_monotonic_traffic():
    base_vals = dict(
        trafico_diario=6500,
        antiguedad_anios=14,
        reparaciones_24m=3,
        tipo_via="colectora",
        precipitacion_mm_30d=25,
        severidad_inspeccionada=2,
    )
    low = calcular_prioridad({**base_vals, "trafico_diario": 500}, True)
    mid = calcular_prioridad(base_vals, True)
    high = calcular_prioridad({**base_vals, "trafico_diario": 9800}, True)

    assert low["puntaje"] < mid["puntaje"] < high["puntaje"]
    assert mid["nivel_incertidumbre"] in {"baja", "media", "alta"}
    assert mid["factores"]

    with pytest.raises(ValueError):
        calcular_prioridad({**base_vals, "trafico_diario": -10}, True)
    with pytest.raises(ValueError):
        calcular_prioridad({**base_vals, "tipo_via": "autopista"}, True)
    with pytest.raises(ValueError):
        calcular_prioridad(base_vals, False)
