"""Modelos supervisados (clasificación): regresión logística y Random Forest.

Flujo (sin fuga de información):
1. Búsqueda de hiperparámetros con GridSearchCV SOLO sobre train (CV estratificada).
2. Probabilidades fuera de fold (OOF) sobre train -> se elige el umbral de decisión.
3. Elección del modelo final con métricas de CV (no con test).
4. Evaluación única en test.
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

try:
    from .config import carpeta_imagenes, carpeta_modelos, carpeta_tablas, columnas_modelo, load_config
    from .data_prep import build_preprocessor, load_split
except ImportError:
    from config import carpeta_imagenes, carpeta_modelos, carpeta_tablas, columnas_modelo, load_config
    from data_prep import build_preprocessor, load_split

COLORES = {"RegresionLogistica": "#2a6f97", "RandomForest": "#c1121f"}


def make_estimators(cfg):
    seed = cfg["division"]["random_state"]
    return {
        "RegresionLogistica": LogisticRegression(class_weight="balanced", max_iter=5000, random_state=seed),
        "RandomForest": RandomForestClassifier(class_weight="balanced_subsample", random_state=seed, n_jobs=1),
    }


def make_pipeline(estimator, cfg):
    return Pipeline([("preprocesador", build_preprocessor(cfg)), ("clasificador", estimator)])


def choose_threshold(y_true, probabilities, min_recall):
    """Umbral que maximiza la precisión sujeto a recall >= min_recall (sobre OOF de train)."""
    candidatos = []
    for t in np.unique(np.r_[0.0, probabilities, 1.0]):
        pred = (probabilities >= t).astype(int)
        recall = recall_score(y_true, pred, zero_division=0)
        if recall >= min_recall:
            candidatos.append((precision_score(y_true, pred, zero_division=0), t, recall))
    if not candidatos:
        raise ValueError("Ningún umbral alcanza el recall mínimo solicitado")
    precision, umbral, recall = max(candidatos, key=lambda fila: (fila[0], fila[1]))
    return float(umbral), float(precision), float(recall)


def classification_metrics(y_true, probabilities, threshold):
    pred = (probabilities >= threshold).astype(int)
    return {
        "umbral": float(threshold),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "average_precision": average_precision_score(y_true, probabilities),
    }


def _guardar(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_curves(y_test, probas, thresholds, path):
    """Curvas ROC y Precisión-Recall de ambos modelos; marca el punto de operación elegido."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    for nombre, p in probas.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        ax1.plot(fpr, tpr, color=COLORES[nombre], label=f"{nombre} (AUC={roc_auc_score(y_test, p):.3f})")
        prec, rec, _ = precision_recall_curve(y_test, p)
        ax2.plot(rec, prec, color=COLORES[nombre], label=f"{nombre} (AP={average_precision_score(y_test, p):.3f})")
        pred = (p >= thresholds[nombre]).astype(int)
        ax2.scatter(recall_score(y_test, pred), precision_score(y_test, pred), color=COLORES[nombre],
                    edgecolor="black", s=70, zorder=5)
    ax1.plot([0, 1], [0, 1], "k--", lw=1, label="Azar")
    ax1.set(title="Curva ROC (test)", xlabel="Tasa de falsos positivos", ylabel="Recall (TPR)")
    ax1.legend(loc="lower right")
    ax2.axhline(np.mean(y_test), color="k", ls="--", lw=1, label=f"Azar ({np.mean(y_test):.2f})")
    ax2.set(title="Curva Precisión-Recall (test); punto = umbral elegido con CV",
            xlabel="Recall", ylabel="Precisión")
    ax2.legend(loc="upper right")
    _guardar(fig, path)


def plot_confusion(y_test, probas, thresholds, path):
    fig, axes = plt.subplots(1, len(probas), figsize=(5.2 * len(probas), 4.4))
    for ax, (nombre, p) in zip(np.atleast_1d(axes), probas.items()):
        m = confusion_matrix(y_test, p >= thresholds[nombre], labels=[0, 1])
        sns.heatmap(m, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Permanece", "Abandona"], yticklabels=["Permanece", "Abandona"])
        ax.set(title=f"{nombre}\numbral = {thresholds[nombre]:.3f}", xlabel="Predicción", ylabel="Valor real")
    _guardar(fig, path)


def run_supervised(cfg=None, verbose=True):
    cfg = cfg or load_config()
    sup, d = cfg["supervisado"], cfg["datos"]
    train, test = load_split(cfg)
    cols = columnas_modelo(cfg)
    X_train, y_train = train[cols], train[d["objetivo"]].astype(int)
    X_test, y_test = test[cols], test[d["objetivo"]].astype(int)
    cv = StratifiedKFold(n_splits=sup["cv_folds"], shuffle=True, random_state=cfg["division"]["random_state"])
    tablas, img, modelos = carpeta_tablas(cfg, "modelado"), carpeta_imagenes(cfg), carpeta_modelos(cfg)

    metricas, cv_resumen, mejores, umbrales, matrices = [], [], [], {}, []
    probas, fitted, oof_ap, importancias = {}, {}, {}, []

    for nombre, estimator in make_estimators(cfg).items():
        pipe = make_pipeline(estimator, cfg)
        rejilla = {f"clasificador__{k}": v for k, v in sup["rejillas"][nombre].items()}
        busqueda = GridSearchCV(pipe, rejilla, scoring=sup["scoring_busqueda"], cv=cv, n_jobs=-1, refit=True)
        busqueda.fit(X_train, y_train)
        pd.DataFrame(busqueda.cv_results_).sort_values("rank_test_score").loc[
            :, ["rank_test_score", "mean_test_score", "std_test_score"]
            + [c for c in busqueda.cv_results_ if c.startswith("param_")]
        ].to_csv(tablas / f"busqueda_hiperparametros_{nombre}.csv", index=False)
        mejor = busqueda.best_estimator_
        mejores.append({"modelo": nombre, **{k.replace("clasificador__", ""): v for k, v in busqueda.best_params_.items()},
                        f"cv_{sup['scoring_busqueda']}": busqueda.best_score_})

        # Probabilidades fuera de fold sobre train -> umbral y métricas de CV
        oof = cross_val_predict(clone(mejor), X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
        umbral, prec_cv, rec_cv = choose_threshold(y_train.to_numpy(), oof, sup["recall_minimo"])
        umbrales[nombre] = umbral
        oof_ap[nombre] = average_precision_score(y_train, oof)
        cv_resumen.append({"modelo": nombre, "umbral_seleccionado": umbral, "precision_cv": prec_cv,
                           "recall_cv": rec_cv, "roc_auc_oof": roc_auc_score(y_train, oof),
                           "average_precision_oof": oof_ap[nombre], "recall_objetivo": sup["recall_minimo"]})

        # Evaluación única en test
        p_test = mejor.predict_proba(X_test)[:, 1]
        probas[nombre], fitted[nombre] = p_test, mejor
        for escenario, t in [("umbral_0_50", 0.5), ("umbral_ajustado_cv", umbral)]:
            fila = classification_metrics(y_test, p_test, t)
            fila.update({"modelo": nombre, "escenario": escenario})
            metricas.append(fila)
            m = confusion_matrix(y_test, p_test >= t, labels=[0, 1])
            matrices.append({"modelo": nombre, "escenario": escenario, "verdadero_negativo": int(m[0, 0]),
                             "falso_positivo": int(m[0, 1]), "falso_negativo": int(m[1, 0]),
                             "verdadero_positivo": int(m[1, 1])})

        # Importancia por permutación (sobre variables originales, en test)
        perm = permutation_importance(mejor, X_test, y_test, scoring="average_precision",
                                      n_repeats=10, random_state=cfg["division"]["random_state"], n_jobs=-1)
        imp = pd.DataFrame({"modelo": nombre, "variable": cols, "importancia": perm.importances_mean,
                            "desv_std": perm.importances_std}).sort_values("importancia", ascending=False)
        importancias.append(imp)
        joblib.dump(mejor, modelos / f"modelo_{nombre}.joblib", compress=3)

    metricas = pd.DataFrame(metricas)[["modelo", "escenario", "umbral", "accuracy", "precision", "recall",
                                       "f1", "roc_auc", "average_precision"]]
    metricas.to_csv(tablas / "metricas_modelos.csv", index=False)
    pd.DataFrame(cv_resumen).to_csv(tablas / "umbrales_y_cv.csv", index=False)
    pd.DataFrame(mejores).to_csv(tablas / "mejores_hiperparametros.csv", index=False)
    pd.DataFrame(matrices).to_csv(tablas / "matrices_confusion.csv", index=False)
    importancias = pd.concat(importancias)
    importancias.to_csv(tablas / "importancia_permutacion.csv", index=False)

    # Coeficientes de la regresión logística (odds ratio)
    lr = fitted["RegresionLogistica"]
    nombres = lr.named_steps["preprocesador"].get_feature_names_out()
    coef = lr.named_steps["clasificador"].coef_[0]
    odds = pd.DataFrame({"variable": nombres, "coeficiente": coef, "odds_ratio": np.exp(coef)})
    odds = odds.sort_values("coeficiente", ascending=False)
    odds.to_csv(tablas / "coeficientes_regresion_logistica.csv", index=False)

    # Modelo final: elegido por average precision OOF en train (no con test)
    final = max(oof_ap, key=oof_ap.get)
    meta = {"modelo_final": final, "criterio_eleccion": "mayor average_precision fuera de fold en train",
            "umbrales": umbrales, "recall_minimo": sup["recall_minimo"], "predictores": cols,
            "average_precision_oof": oof_ap}
    (modelos / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # Gráficos
    plot_curves(y_test, probas, umbrales, img / "10_curvas_roc_pr.png")
    plot_confusion(y_test, probas, umbrales, img / "11_matrices_confusion.png")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=False)
    for ax, nombre in zip(axes, probas):
        top = importancias[importancias["modelo"] == nombre].head(10).iloc[::-1]
        ax.barh(top["variable"], top["importancia"], xerr=top["desv_std"], color=COLORES[nombre])
        ax.set(title=f"{nombre}: importancia por permutación (top 10)", xlabel="Caída de average precision")
    _guardar(fig, img / "12_importancia_variables.png")
    top_odds = pd.concat([odds.head(8), odds.tail(8)]).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top_odds["variable"].str.replace("categorical__", "").str.replace("numeric__", ""),
            top_odds["coeficiente"], color=np.where(top_odds["coeficiente"] > 0, "#c1121f", "#2a6f97"))
    ax.axvline(0, color="k", lw=1)
    ax.set(title="Regresión logística: coeficientes más extremos\n(rojo = sube el riesgo, azul = lo baja)",
           xlabel="Coeficiente (variables escaladas / One-Hot)")
    _guardar(fig, img / "13_coeficientes_regresion_logistica.png")

    if verbose:
        print(metricas.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(pd.DataFrame(cv_resumen).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print("Modelo final (por CV):", final)
    return {"metricas": metricas, "cv": pd.DataFrame(cv_resumen), "mejores": pd.DataFrame(mejores),
            "importancias": importancias, "odds": odds, "meta": meta, "probas": probas, "y_test": y_test}


def main():
    run_supervised()


if __name__ == "__main__":
    main()
