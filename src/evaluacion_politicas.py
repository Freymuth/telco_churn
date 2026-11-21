"""Compara políticas de decisión de Telco con umbrales elegidos en entrenamiento."""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .config import carpeta_tablas, columnas_modelo, load_config
from .data_prep import load_split
from .train import classification_metrics, make_pipeline


def threshold_options(y, probabilities):
    """Obtiene métricas para cada umbral candidato sin reajustar el modelo."""
    precision, recall, thresholds = precision_recall_curve(y, probabilities)
    # La curva añade un punto sin umbral asociado (ninguna alerta).
    thresholds = np.r_[thresholds, np.nextafter(probabilities.max(), np.inf)]
    positives = int(y.sum())
    true_positives = np.rint(recall * positives).astype(int)
    false_negatives = positives - true_positives
    # searchsorted cuenta las alertas también si un umbral tiene cero aciertos.
    predicted_positives = len(y) - np.searchsorted(np.sort(probabilities), thresholds)
    false_positives = predicted_positives - true_positives
    return pd.DataFrame({
        "umbral": thresholds,
        "precision": np.r_[precision[:-1], 0.0],
        "recall": recall,
        "accuracy": 1 - (false_negatives + false_positives) / len(y),
    })


def audit():
    cfg = load_config()
    train, test = load_split(cfg)
    predictors = columnas_modelo(cfg)
    target = cfg["datos"]["objetivo"]
    customer_id = cfg["datos"]["id"]
    if not train[customer_id].is_unique or not test[customer_id].is_unique:
        raise ValueError("Se encontraron clientes duplicados dentro de una partición.")
    if set(train[customer_id]) & set(test[customer_id]):
        raise ValueError("Se encontraron clientes compartidos entre train y test.")

    X_train, y_train = train[predictors], train[target]
    X_test, y_test = test[predictors], test[target]
    seed = cfg["division"]["random_state"]
    cv = StratifiedKFold(n_splits=cfg["supervisado"]["cv_folds"], shuffle=True, random_state=seed)
    candidates = {
        "LogisticaSinPonderacion": LogisticRegression(C=1, max_iter=5000),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=150, max_leaf_nodes=15, l2_regularization=1.0, random_state=seed
        ),
    }
    all_options = []
    for name, estimator in candidates.items():
        pipeline = make_pipeline(estimator, cfg)
        probabilities = cross_val_predict(pipeline, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        options = threshold_options(y_train, probabilities)
        options["modelo"] = name
        all_options.append(options)

    options = pd.concat(all_options, ignore_index=True)
    # Se fija cada política con predicciones fuera de fold de entrenamiento.
    # El objetivo de 82 % en CV deja un margen para la referencia de 80 % en prueba.
    policies = (
        ("maxima_exactitud", 0.0, ["accuracy", "recall", "umbral"]),
        ("deteccion_ampliada", 0.82, ["precision", "recall", "umbral"]),
    )
    selected = []
    for policy, minimum_recall, ordering in policies:
        eligible = options.loc[options["recall"] >= minimum_recall]
        selected.append((policy, eligible.sort_values(ordering, ascending=False).iloc[0]))

    fitted_probabilities = {}
    for name in dict.fromkeys(row["modelo"] for _, row in selected):
        pipeline = make_pipeline(candidates[name], cfg).fit(X_train, y_train)
        fitted_probabilities[name] = pipeline.predict_proba(X_test)[:, 1]

    rows = []
    majority = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    predictions = majority.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    rows.append(dict(
        politica="clase_mayoritaria", modelo="DummyClassifier",
        accuracy=accuracy_score(y_test, predictions), precision=0.0, recall=0.0,
        f1=0.0, roc_auc=0.5, average_precision=y_test.mean(),
        tn=tn, fp=fp, fn=fn, tp=tp,
    ))
    for policy, row in selected:
        name, threshold = row["modelo"], row["umbral"]
        probabilities = fitted_probabilities[name]
        tn, fp, fn, tp = confusion_matrix(y_test, probabilities >= threshold, labels=[0, 1]).ravel()
        rows.append(dict(
            politica=policy, modelo=name, accuracy_oof=row["accuracy"],
            precision_oof=row["precision"], recall_oof=row["recall"],
            **classification_metrics(y_test, probabilities, threshold),
            tn=tn, fp=fp, fn=fn, tp=tp,
        ))

    results = pd.DataFrame(rows)
    destination = carpeta_tablas(cfg, "modelado") / "comparacion_politicas.csv"
    results.to_csv(destination, index=False, float_format="%.8f")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    audit()
