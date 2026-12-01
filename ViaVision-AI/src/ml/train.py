"""Entrenamiento, validación cruzada agrupada, evaluación y gráficos del módulo ML."""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit, GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import ROOT, get_logger, load_settings
from src.data.synthetic import validate_tabular_frame
from src.ml.baseline import SeverityTrafficRuleBaseline
from src.ml.priority import CLASSES, FEATURES, VIA

logger = get_logger(__name__)


def _eval_split(estimator, X_split: pd.DataFrame, y_split: pd.Series) -> dict:
    """Evalúa Macro-F1, recall de clase alta, MAE ordinal (baja=0..alta=2) y exactitud."""
    preds = estimator.predict(X_split)
    actual_idx = y_split.map(CLASSES.index).to_numpy()
    pred_idx = np.array([CLASSES.index(p) for p in preds])
    alta_recall = (
        float(recall_score(y_split, preds, labels=["alta"], average=None, zero_division=0)[0])
        if "alta" in CLASSES
        else 0.0
    )
    return {
        "f1_macro": round(
            float(f1_score(y_split, preds, labels=CLASSES, average="macro", zero_division=0)),
            4,
        ),
        "recall_alta": round(alta_recall, 4),
        "mae_ordinal": round(float(mean_absolute_error(actual_idx, pred_idx)), 4),
        "exactitud": round(float(accuracy_score(y_split, preds)), 4),
        "matriz": confusion_matrix(y_split, preds, labels=CLASSES).tolist(),
    }


def _subgroup_analysis(
    estimator,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    g_test: pd.Series | None = None,
) -> list[dict]:
    """Calcula métricas en test por subgrupo reportando soporte cero y Macro-F1 presente."""
    preds = pd.Series(estimator.predict(X_test), index=X_test.index)
    rows: list[dict] = []

    for col, values in [
        ("tipo_via", sorted(X_test["tipo_via"].unique())),
        ("severidad_inspeccionada", sorted(X_test["severidad_inspeccionada"].unique())),
    ]:
        for val in values:
            mask = X_test[col] == val
            if not mask.any():
                continue
            yt = y_test[mask]
            yp = preds[mask]
            actual_idx = yt.map(CLASSES.index).to_numpy()
            pred_idx = np.array([CLASSES.index(p) for p in yp])
            support = {cls: int((yt == cls).sum()) for cls in CLASSES}
            zero_classes = [cls for cls in CLASSES if support[cls] == 0]
            present_classes = [cls for cls in CLASSES if support[cls] > 0]
            f1_all = round(
                float(f1_score(yt, yp, labels=CLASSES, average="macro", zero_division=0)),
                4,
            )
            f1_present = round(
                float(f1_score(yt, yp, labels=present_classes, average="macro", zero_division=0)),
                4,
            )
            row = {
                "subgrupo": f"{col}={val}",
                "n": int(mask.sum()),
                "f1_macro": f1_all,
                "macro_f1": f1_all,
                "macro_f1_clases_presentes": f1_present,
                "clases_soporte_cero": ",".join(zero_classes),
                "mae_ordinal": round(float(mean_absolute_error(actual_idx, pred_idx)), 4),
                "exactitud": round(float(accuracy_score(yt, yp)), 4),
                "soporte_baja": support.get("baja", 0),
                "soporte_media": support.get("media", 0),
                "soporte_alta": support.get("alta", 0),
            }
            if g_test is not None:
                row["n_tramos"] = int(g_test[mask].nunique())
            rows.append(row)
    return rows


def _save_figures(scores: dict, best_name: str, subgroups: list[dict]) -> None:
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Comparación Train / Validación / Test
    names = list(scores.keys())
    f1_train = [scores[n]["f1_train"] for n in names]
    f1_val = [scores[n]["f1_validacion"] for n in names]
    f1_test = [scores[n]["f1_test"] for n in names]

    x = np.arange(len(names))
    w = 0.26
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(x - w, f1_train, width=w, label="Train", color="#8ab0ab")
    ax.bar(x, f1_val, width=w, label="Validación CV", color="#006e65")
    ax.bar(x + w, f1_test, width=w, label="Test intacto", color="#122c2b")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Macro-F1")
    ax.set_title("Comparación de modelos tabulares (Train / Validación / Test)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(results_dir / "fig_ml_comparacion.png", dpi=150)
    plt.close(fig)

    # 2. Matriz de confusión del mejor modelo
    cm = np.array(scores[best_name]["matriz"])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm, cmap="YlGn")
    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels([c.capitalize() for c in CLASSES])
    ax.set_yticklabels([c.capitalize() for c in CLASSES])
    ax.set_xlabel("Predicho")
    ax.set_ylabel("Real")
    ax.set_title(f"Matriz de confusión en test ({best_name})")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "#122c2b", fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(results_dir / "fig_ml_matriz_confusion.png", dpi=150)
    plt.close(fig)

    # 3. Análisis por subgrupo en test
    sub_df = pd.DataFrame(subgroups)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.barh(sub_df["subgrupo"], sub_df["mae_ordinal"], color="#006e65")
    ax.set_xlabel("MAE ordinal en test (menor es mejor)")
    ax.set_title(f"Error ordinal por subgrupo en test ({best_name})")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(results_dir / "fig_ml_subgrupos.png", dpi=150)
    plt.close(fig)


def _build_preprocessor(numeric: list[str]) -> ColumnTransformer:
    """Construye un preprocesador independiente por estimador para evitar estado compartido."""
    return ColumnTransformer(
        [
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            (
                "category",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore"),
                ),
                ["tipo_via"],
            ),
        ]
    )


def _partition_stats(y_part: pd.Series, g_part: pd.Series) -> dict:
    """Resume observaciones, tramos únicos y soporte por clase de una partición."""
    return {
        "n_obs": int(len(y_part)),
        "n_tramos": int(g_part.nunique()),
        "soporte_clases": {cls: int((y_part == cls).sum()) for cls in CLASSES},
    }


def _compute_train_traffic_ranges(x_train: pd.DataFrame, g_train: pd.Series) -> dict[str, dict]:
    """Calcula cuantiles de trafico_diario por tipo_via exclusivamente sobre train."""
    ranges: dict[str, dict] = {}
    ordered_types = [v for v in VIA if v in set(x_train["tipo_via"])]
    extra_types = sorted(set(x_train["tipo_via"]) - set(ordered_types))
    for road_type in ordered_types + extra_types:
        mask = x_train["tipo_via"] == road_type
        vals = pd.to_numeric(x_train.loc[mask, "trafico_diario"], errors="coerce").dropna().to_numpy(dtype=float)
        if len(vals) == 0:
            continue
        ranges[str(road_type)] = {
            "n_obs": int(len(vals)),
            "n_tramos": int(g_train.loc[mask].nunique()),
            "min": round(float(np.min(vals)), 2),
            "p5": round(float(np.percentile(vals, 5)), 2),
            "p50": round(float(np.percentile(vals, 50)), 2),
            "p95": round(float(np.percentile(vals, 95)), 2),
            "max": round(float(np.max(vals)), 2),
        }
    return ranges


def _classify_collector_traffic(col_stats: dict | None, eval_values: tuple[int, ...] = (500, 9800)) -> dict:
    """Clasifica valores de prueba de vía colectora respecto al rango observado en train."""
    if not col_stats:
        return {}
    evaluations: dict[str, dict] = {}
    for val in eval_values:
        in_min_max = col_stats["min"] <= val <= col_stats["max"]
        in_p5_p95 = col_stats["p5"] <= val <= col_stats["p95"]
        classification = "interpolacion" if in_min_max else "extrapolacion"
        if val < col_stats["min"]:
            detail = (
                f"{val} veh/día es inferior al mínimo observado en train ({col_stats['min']}) "
                f"y al p5 ({col_stats['p5']}): extrapolación por cola inferior."
            )
        elif val > col_stats["max"]:
            detail = (
                f"{val} veh/día supera el máximo observado en train ({col_stats['max']}) "
                f"y al p95 ({col_stats['p95']}): extrapolación por cola superior."
            )
        else:
            detail = (
                f"{val} veh/día está dentro del rango observado en train "
                f"[{col_stats['min']}, {col_stats['max']}] (p5–p95: [{col_stats['p5']}, {col_stats['p95']}])."
            )
        evaluations[str(val)] = {
            "clasificacion": classification,
            "en_rango_min_max": bool(in_min_max),
            "en_rango_p5_p95": bool(in_p5_p95),
            "detalle": detail,
        }
    return {
        "columna": "trafico_diario",
        "tipo_via": "colectora",
        "particion": "train",
        **col_stats,
        "evaluacion_valores": evaluations,
    }


def _build_methodology(demo: bool, group: str, test_size: float, cv_splits: int, seed: int) -> dict:
    """Documenta la metodología reproducible de generación, partición, CV y métricas."""
    gen_doc = (
        {
            "descripcion": (
                f"Generación sintética agrupada por {group} (120 tramos, 3 obs/tramo, seed={seed}) "
                "manteniendo constante tipo_via y progresión monotónica de antiguedad_anios."
            ),
            "trafico_base_por_tipo_via": {
                "local": [300, 3200],
                "colectora": [2500, 7200],
                "arterial": [5500, 10200],
            },
            "perturbacion_trafico_intra_tramo": "clip(round(base_traffic * Uniform(0.88, 1.12)), 100, 10500)",
            "bonus_tipo_via": {"local": 0.0, "colectora": 0.35, "arterial": 0.65},
            "formula_puntaje": (
                "score = trafico_diario / 2800.0 + antiguedad_anios / 18.0 + "
                "reparaciones_24m / 5.5 + precipitacion_mm_30d / 180.0 + "
                "severidad_inspeccionada * 1.10 + road_bonus + Normal(0.0, 0.55)"
            ),
            "ruido_gaussiano": {"media": 0.0, "desviacion_estandar": 0.55},
            "umbrales_clases": {
                "baja": "score < 4.35",
                "media": "4.35 <= score < 6.65",
                "alta": "score >= 6.65",
            },
        }
        if demo
        else {"descripcion": "Entrenamiento sobre registros tabulares externos aportados mediante CSV."}
    )
    return {
        "generacion_sintetica": gen_doc,
        "particion_holdout": {
            "metodo": "GroupShuffleSplit",
            "columna_agrupacion": group,
            "test_size": test_size,
            "random_state": seed,
            "tramos_disjuntos_verificados": True,
        },
        "validacion_cruzada": {
            "metodo": "StratifiedGroupKFold",
            "n_splits": cv_splits,
            "shuffle": True,
            "random_state": seed,
            "columna_agrupacion": group,
            "solo_sobre_train": True,
            "tramos_disjuntos_por_fold_verificados": True,
        },
        "control_fugas_preprocesamiento": (
            "Todos los imputadores, escaladores (StandardScaler) y codificadores (OneHotEncoder) se "
            "encapsulan dentro de Pipeline de scikit-learn, y SeverityTrafficRuleBaseline calcula "
            "percentiles [33.3, 66.7] de trafico_diario y mediana de severidad únicamente dentro de fit(). "
            "GridSearchCV clona el estimador en cada fold de StratifiedGroupKFold sobre x_train y reentrena "
            "el mejor candidato sobre x_train completo sin acceder a validación ni test."
        ),
        "seleccion_modelo_ganador": (
            "La selección del modelo ganador se realiza exclusivamente mediante f1_validacion "
            "(media de Macro-F1 en validación cruzada agrupada sobre train) entre modelos seleccionables, "
            "sin usar métricas de test."
        ),
        "explicacion_mae_ordinal": (
            "El MAE ordinal asigna valores enteros ordenados a las clases (baja=0, media=1, alta=2) "
            "y calcula la media de |y - y_hat| sobre las observaciones evaluadas. Penaliza con 1.0 los "
            "errores entre clases adyacentes (baja<->media o media<->alta) y con 2.0 los errores extremos "
            "(baja<->alta), reflejando la severidad ordinal de cada equivocación (0.0 es óptimo)."
        ),
    }


def train_priority_models(frame: pd.DataFrame, demo: bool = True, group: str = "id_tramo") -> dict:
    """Entrena baselines y candidatos con partición por tramo, CV agrupada y cero fugas.

    Metodología verificada:
    1. Holdout agrupado por ``group`` (``GroupShuffleSplit``) garantizando disjunción estricta de tramos.
    2. Validación cruzada estratificada y agrupada por ``group`` (``StratifiedGroupKFold``) solo sobre train.
    3. Preprocesadores (imputación, escalado, one-hot) y cuantiles del baseline ajustados exclusivamente
       dentro de cada fold de entrenamiento vía ``Pipeline`` y ``GridSearchCV``, sin fuga entre folds ni test.
    4. Selección del modelo ganador exclusivamente por ``f1_validacion`` (Macro-F1 medio en CV sobre train).
    """
    settings = load_settings().get("ml", {})
    seed = int(settings.get("seed", 42))
    test_size = float(settings.get("test_size", 0.25))
    cv_splits = int(settings.get("cv_splits", 4))

    cleaned = validate_tabular_frame(frame, group)
    x, y, groups = cleaned[FEATURES], cleaned["prioridad_validada"], cleaned[group]
    train_rows, test_rows = next(
        GroupShuffleSplit(test_size=test_size, random_state=seed).split(x, y, groups)
    )
    if any(set(y.iloc[rows]) != set(CLASSES) for rows in (train_rows, test_rows)):
        raise ValueError("Cada partición debe contener las tres clases.")

    x_train, y_train, g_train = x.iloc[train_rows], y.iloc[train_rows], groups.iloc[train_rows]
    x_test, y_test, g_test = x.iloc[test_rows], y.iloc[test_rows], groups.iloc[test_rows]
    if not set(g_train).isdisjoint(set(g_test)):
        raise ValueError("Se detectó solapamiento de tramos entre train y test.")

    numeric = [f for f in FEATURES if f != "tipo_via"]
    cv = StratifiedGroupKFold(n_splits=cv_splits, shuffle=True, random_state=seed)
    cv_fold_indices = list(cv.split(x_train, y_train, g_train))
    cv_folds_info: list[dict] = []
    for fold_idx, (f_tr, f_va) in enumerate(cv_fold_indices, start=1):
        g_f_tr, g_f_va = g_train.iloc[f_tr], g_train.iloc[f_va]
        if not set(g_f_tr).isdisjoint(set(g_f_va)):
            raise ValueError(f"Se detectó solapamiento de tramos en el fold {fold_idx}.")
        cv_folds_info.append(
            {
                "fold": fold_idx,
                "train": _partition_stats(y_train.iloc[f_tr], g_f_tr),
                "validacion": _partition_stats(y_train.iloc[f_va], g_f_va),
            }
        )

    specs = {
        "regla_baseline": (SeverityTrafficRuleBaseline(), {}, False),
        "dummy_frecuente": (
            make_pipeline(_build_preprocessor(numeric), DummyClassifier(strategy="most_frequent")),
            {},
            False,
        ),
        "regresion_logistica": (
            make_pipeline(_build_preprocessor(numeric), LogisticRegression(max_iter=1000)),
            {"logisticregression__C": [0.2, 1.0, 5.0]},
            True,
        ),
        "random_forest": (
            make_pipeline(_build_preprocessor(numeric), RandomForestClassifier(n_estimators=100, random_state=seed)),
            {"randomforestclassifier__max_depth": [4, 8, None]},
            True,
        ),
        "gradient_boosting": (
            make_pipeline(_build_preprocessor(numeric), GradientBoostingClassifier(random_state=seed)),
            {
                "gradientboostingclassifier__max_depth": [2, 3],
                "gradientboostingclassifier__learning_rate": [0.05, 0.1],
                "gradientboostingclassifier__n_estimators": [60, 120],
            },
            True,
        ),
    }

    models, scores = {}, {}
    for name, (estimator, grid, selectable) in specs.items():
        search = GridSearchCV(
            estimator,
            grid,
            scoring="f1_macro",
            cv=cv_fold_indices,
            error_score="raise",
        )
        search.fit(x_train, y_train)
        best_est = search.best_estimator_
        tr_metrics = _eval_split(best_est, x_train, y_train)
        te_metrics = _eval_split(best_est, x_test, y_test)
        best_idx = int(search.best_index_)
        cv_std = float(search.cv_results_["std_test_score"][best_idx])
        fold_scores = [
            round(float(search.cv_results_[f"split{i}_test_score"][best_idx]), 4)
            for i in range(cv_splits)
        ]

        models[name] = best_est
        scores[name] = {
            "seleccionable": selectable,
            "f1_train": tr_metrics["f1_macro"],
            "recall_alta_train": tr_metrics["recall_alta"],
            "mae_train": tr_metrics["mae_ordinal"],
            "f1_validacion": round(float(search.best_score_), 4),
            "f1_validacion_std": round(cv_std, 4),
            "f1_validacion_por_fold": fold_scores,
            "parametros": search.best_params_,
            "f1_test": te_metrics["f1_macro"],
            "macro_f1": te_metrics["f1_macro"],
            "recall_alta": te_metrics["recall_alta"],
            "mae_ordinal": te_metrics["mae_ordinal"],
            "exactitud_test": te_metrics["exactitud"],
            "matriz": te_metrics["matriz"],
        }

    candidates = [k for k, v in scores.items() if v["seleccionable"]]
    best_name = max(candidates, key=lambda k: scores[k]["f1_validacion"])

    suffix = "demo" if demo else "validado"
    (ROOT / "models").mkdir(parents=True, exist_ok=True)
    (ROOT / "results").mkdir(parents=True, exist_ok=True)
    joblib.dump(models[best_name], ROOT / "models" / f"{suffix}.joblib")

    subgroups = _subgroup_analysis(models[best_name], x_test, y_test, g_test=g_test)
    _save_figures(scores, best_name, subgroups)

    total_stats = _partition_stats(y, groups)
    train_stats = _partition_stats(y_train, g_train)
    test_stats = _partition_stats(y_test, g_test)
    cv_n_obs_val = "|".join(str(f["validacion"]["n_obs"]) for f in cv_folds_info)
    cv_n_tramos_val = "|".join(str(f["validacion"]["n_tramos"]) for f in cv_folds_info)

    comparison_rows = [
        {
            "modelo": k,
            "tipo": "candidato" if v["seleccionable"] else "baseline",
            "f1_train": v["f1_train"],
            "f1_validacion": v["f1_validacion"],
            "f1_validacion_std": v["f1_validacion_std"],
            "f1_test": v["f1_test"],
            "macro_f1": v["macro_f1"],
            "recall_alta_train": v["recall_alta_train"],
            "recall_alta": v["recall_alta"],
            "mae_train": v["mae_train"],
            "mae_ordinal_test": v["mae_ordinal"],
            "mae_ordinal": v["mae_ordinal"],
            "exactitud_test": v["exactitud_test"],
            "n_obs_train": train_stats["n_obs"],
            "n_tramos_train": train_stats["n_tramos"],
            "n_obs_test": test_stats["n_obs"],
            "n_tramos_test": test_stats["n_tramos"],
            "soporte_train_baja": train_stats["soporte_clases"].get("baja", 0),
            "soporte_train_media": train_stats["soporte_clases"].get("media", 0),
            "soporte_train_alta": train_stats["soporte_clases"].get("alta", 0),
            "soporte_test_baja": test_stats["soporte_clases"].get("baja", 0),
            "soporte_test_media": test_stats["soporte_clases"].get("media", 0),
            "soporte_test_alta": test_stats["soporte_clases"].get("alta", 0),
            "cv_folds": cv_splits,
            "cv_n_obs_val": cv_n_obs_val,
            "cv_n_tramos_val": cv_n_tramos_val,
        }
        for k, v in scores.items()
    ]
    pd.DataFrame(comparison_rows).to_csv(
        ROOT / "results" / f"ml_tabla_comparativa{'' if demo else '_validado'}.csv",
        index=False,
    )
    pd.DataFrame(subgroups).to_csv(
        ROOT / "results" / f"ml_subgrupos{'' if demo else '_validado'}.csv",
        index=False,
    )

    cleaned.assign(particion=np.where(cleaned.index.isin(test_rows), "test", "train"))[
        [group, "particion"]
    ].drop_duplicates().to_csv(ROOT / "results" / f"split_{suffix}.csv", index=False)

    train_traffic_ranges = _compute_train_traffic_ranges(x_train, g_train)
    collector_range = _classify_collector_traffic(train_traffic_ranges.get("colectora"))

    report = {
        "origen": "sintético" if demo else "archivo aportado",
        "modelo": best_name,
        "clases": CLASSES,
        "train": int(len(train_rows)),
        "test": int(len(test_rows)),
        "grupos_train": int(g_train.nunique()),
        "grupos_test": int(g_test.nunique()),
        "particiones": {
            "total": total_stats,
            "train": train_stats,
            "test": test_stats,
            "cv_folds": cv_folds_info,
        },
        "metodologia": _build_methodology(demo, group, test_size, cv_splits, seed),
        "rangos_trafico_train": train_traffic_ranges,
        "rango_trafico_colectora": collector_range,
        "resultados": scores,
        "subgrupos_test": subgroups,
    }
    (ROOT / "results" / f"ml_{suffix}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "Entrenamiento ML completado (%s): ganador=%s, f1_val=%.4f, f1_test=%.4f",
        suffix,
        best_name,
        scores[best_name]["f1_validacion"],
        scores[best_name]["f1_test"],
    )
    return report
