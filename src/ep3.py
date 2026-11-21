"""Evaluación Parcial 3: ensambles, ajuste y generalización para Telco."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from .business import metricas_por_grupo, simular, tabla_deciles
from .config import carpeta_modelos, carpeta_tablas, columnas_modelo, load_config
from .data_prep import load_split, run_cleaning, run_split
from .eda import run_eda
from .evaluacion_politicas import threshold_options
from .segmentation import run_segmentation
from .train import classification_metrics, make_pipeline


def candidate_models(seed):
    return {
        "RegresionLogistica": (
            LogisticRegression(max_iter=2000),
            {"C": [0.03, 0.3, 1, 10], "class_weight": [None, "balanced"]},
        ),
        "ArbolDecision": (
            DecisionTreeClassifier(random_state=seed),
            {"max_depth": [4, 6, 10, None], "min_samples_leaf": [1, 20, 50]},
        ),
        "RandomForest": (
            RandomForestClassifier(n_estimators=160, random_state=seed, n_jobs=1),
            {"max_depth": [8, None], "min_samples_leaf": [1, 12, 30]},
        ),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(random_state=seed, early_stopping=False),
            {"max_iter": [100, 200], "max_leaf_nodes": [7, 15, 31], "l2_regularization": [0, 2]},
        ),
    }


def nested_predictions(pipeline, grid, x, y, outer_folds, seed, model):
    """Devuelve predicciones externas y evidencia del ajuste interno por fold."""
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    search = GridSearchCV(
        pipeline, {f"clasificador__{name}": values for name, values in grid.items()},
        cv=inner, scoring="average_precision", n_jobs=1, error_score="raise",
    )
    probabilities = np.empty(len(y))
    details = []
    for fold, (train_idx, validation_idx) in enumerate(outer_folds, 1):
        search.fit(x.iloc[train_idx], y.iloc[train_idx])
        probabilities[validation_idx] = search.predict_proba(x.iloc[validation_idx])[:, 1]
        details.append({
            "modelo": model, "fold_externo": fold, "ap_cv_interna": search.best_score_,
            "parametros": json.dumps(search.best_params_, sort_keys=True),
        })
    return probabilities, details, search


def run_supervised_ep3(cfg=None):
    cfg = cfg or load_config()
    train, test = load_split(cfg)
    target, key = cfg["datos"]["objetivo"], cfg["datos"]["id"]
    if not train[key].is_unique or not test[key].is_unique or set(train[key]).intersection(test[key]):
        raise ValueError("La división debe tener clientes únicos y ningún cliente compartido.")
    predictors = columnas_modelo(cfg)
    x, y = train[predictors], train[target]
    seed = cfg["division"]["random_state"]
    outer = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(x, y))
    min_recall = cfg["supervisado"]["recall_minimo"]
    validation, folds, fitted, details, grid_results = [], [], {}, [], []
    for model, (estimator, grid) in candidate_models(seed).items():
        print(f"Validación anidada: {model}", flush=True)
        pipeline = make_pipeline(estimator, cfg)
        default = cross_val_predict(pipeline, x, y, cv=outer, method="predict_proba")[:, 1]
        tuned, fold_details, search = nested_predictions(pipeline, grid, x, y, outer, seed, model)
        details.extend(fold_details)
        search.fit(x, y)
        combinations = pd.DataFrame(search.cv_results_)[
            ["rank_test_score", "mean_test_score", "std_test_score", "params"]
        ].sort_values("rank_test_score")
        combinations["modelo"] = model
        combinations["params"] = combinations["params"].map(lambda value: json.dumps(value, sort_keys=True))
        grid_results.append(combinations)
        fitted[model] = search.best_estimator_
        for variant, probabilities in (("base", default), ("ajustado", tuned)):
            for fold, (_, idx) in enumerate(outer, 1):
                folds.append({
                    "modelo": model, "variante": variant, "fold_externo": fold,
                    "ap": average_precision_score(y.iloc[idx], probabilities[idx]),
                })
            threshold = threshold_options(y, probabilities)
            threshold = threshold.loc[threshold.recall.ge(min_recall)].sort_values(
                ["precision", "umbral"], ascending=False
            ).iloc[0]
            validation.append({
                "modelo": model, "variante": variant,
                **classification_metrics(y, probabilities, threshold.umbral),
                # La estimación fold a fold evita comparar escalas entre modelos de folds distintos.
                "ap_media_folds": np.mean([row["ap"] for row in folds[-len(outer):]]),
                "ap_sd_folds": np.std([row["ap"] for row in folds[-len(outer):]], ddof=1),
            })
    validation = pd.DataFrame(validation)
    tuned = validation.loc[validation.variante.eq("ajustado")].copy()
    tuned["cumple_precision_oof"] = tuned.precision.ge(0.53)
    chosen = tuned.sort_values(["cumple_precision_oof", "ap_media_folds"], ascending=False).iloc[0]
    # Los resultados de test se calculan después de elegir la estrategia y los umbrales.
    x_test, y_test = test[predictors], test[target]
    test_rows, campaign_rows = [], []
    winner_probs = None
    for row in tuned.itertuples():
        probabilities = fitted[row.modelo].predict_proba(x_test)[:, 1]
        scores = classification_metrics(y_test, probabilities, row.umbral)
        tn, fp, fn, tp = confusion_matrix(y_test, probabilities >= row.umbral, labels=[0, 1]).ravel()
        lift10 = tabla_deciles(y_test, probabilities).iloc[0].lift
        test_rows.append({
            "modelo": row.modelo, **scores, "lift10": lift10, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        })
        campaign = simular(test, probabilities, row.umbral, cfg)
        campaign.insert(0, "modelo", row.modelo)
        campaign_rows.append(campaign)
        if row.modelo == chosen.modelo:
            winner_probs = probabilities

    tables = carpeta_tablas(cfg, "ep3")
    comparison = pd.DataFrame(test_rows)
    campaigns = pd.concat(campaign_rows, ignore_index=True)
    fairness = metricas_por_grupo(test, winner_probs, chosen.umbral, cfg)
    deciles = tabla_deciles(y_test, winner_probs)
    sensitivity = pd.concat([
        simular(test, winner_probs, chosen.umbral, cfg, tasa_exito=tasa).assign(tasa_exito=tasa)
        for tasa in cfg["negocio"]["tasas_sensibilidad"]
    ], ignore_index=True)
    for filename, data in {
        "validacion_anidada": validation, "folds_externos": pd.DataFrame(folds),
        "ajuste_por_fold": pd.DataFrame(details), "rejillas_finales": pd.concat(grid_results),
        "prueba": comparison, "campanas": campaigns, "equidad": fairness,
        "deciles": deciles, "sensibilidad": sensitivity,
    }.items():
        data.to_csv(tables / f"{filename}.csv", index=False, float_format="%.8f")
    winner = fitted[chosen.modelo]
    metadata = {
        "modelo": chosen.modelo, "umbral": float(chosen.umbral), "predictores": predictors,
        "hiperparametros": {
            name.split("__", 1)[1]: value
            for name, value in winner.get_params().items()
            if name.startswith("clasificador__") and name.split("__", 1)[1] in candidate_models(seed)[chosen.modelo][1]
        },
        "criterion": "Precisión OOF >= 0.53 a recall OOF >= 0.70, luego mayor AP media externa",
    }
    joblib.dump(winner, carpeta_modelos(cfg) / "modelo_EP3.joblib", compress=3)
    (tables / "seleccion.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"validacion": validation, "prueba": comparison, "campanas": campaigns, "equidad": fairness,
            "deciles": deciles, "sensibilidad": sensitivity, "seleccion": metadata}


def main():
    cfg = load_config()
    with threadpool_limits(limits=2):
        run_cleaning(cfg)
        run_split(cfg)
        run_eda(cfg)
        result = run_supervised_ep3(cfg)
        run_segmentation(cfg, verbose=False)
    print(result["prueba"].to_string(index=False))
    print("Modelo elegido:", result["seleccion"]["modelo"])


if __name__ == "__main__":
    main()
