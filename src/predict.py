"""Predicción para clientes nuevos con el modelo final guardado en models/.

Uso desde la raíz del proyecto:
    python -m src.predict --demo                              # 3 clientes de ejemplo (alto, medio y bajo riesgo)
    python -m src.predict --csv clientes.csv --salida out.csv # archivo con las columnas de data/raw
    python -m src.predict --json '{"tenure": 3, ...}'         # un cliente en formato JSON

La salida es una PRIORIZACIÓN para revisión comercial; no debe usarse para decisiones automáticas.
"""
import argparse
import json

import joblib
import pandas as pd

try:
    from .config import carpeta_modelos, columnas_modelo, load_config
    from .data_prep import load_split
    from .segmentation import ETIQUETAS  # noqa: F401  (también registra la clase Segmentador)
except ImportError:
    from config import carpeta_modelos, columnas_modelo, load_config
    from data_prep import load_split
    from segmentation import ETIQUETAS  # noqa: F401


def load_artifacts(cfg=None):
    cfg = cfg or load_config()
    carpeta = carpeta_modelos(cfg)
    meta = json.loads((carpeta / "metadata.json").read_text(encoding="utf-8"))
    return {
        "cfg": cfg,
        "meta": meta,
        "modelo": joblib.load(carpeta / f"modelo_{meta['modelo_final']}.joblib"),
        "segmentador": joblib.load(carpeta / "segmentador_kmeans.joblib"),
    }


def prepare_input(df, cfg):
    """Valida columnas y aplica la misma corrección de TotalCharges que en la limpieza."""
    cols = columnas_modelo(cfg)
    faltantes = [c for c in cols if c not in df.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas requeridas: {faltantes}")
    d = df.copy()
    d["TotalCharges"] = pd.to_numeric(d["TotalCharges"], errors="coerce")
    d.loc[d["TotalCharges"].isna() & d["tenure"].eq(0), "TotalCharges"] = 0
    if d[cols].isna().any().any():
        raise ValueError("Hay valores faltantes en las columnas requeridas")
    return d


def predict_customers(df, artifacts=None):
    """Devuelve probabilidad de abandono, alerta según el umbral elegido en CV y segmento K-Means."""
    art = artifacts or load_artifacts()
    cfg, meta = art["cfg"], art["meta"]
    d = prepare_input(df, cfg)
    cols = columnas_modelo(cfg)
    umbral = meta["umbrales"][meta["modelo_final"]]
    prob = art["modelo"].predict_proba(d[cols])[:, 1]
    seg = art["segmentador"].predict(d, cols)
    salida = pd.DataFrame({
        "prob_abandono": prob.round(4),
        "alerta_riesgo": prob >= umbral,
        "segmento": [f"Segmento {ETIQUETAS[s]}" for s in seg],
        "umbral_usado": round(umbral, 4),
    })
    if cfg["datos"]["id"] in d.columns:
        salida.insert(0, cfg["datos"]["id"], d[cfg["datos"]["id"]].to_numpy())
    return salida


def demo(art):
    """Selecciona del conjunto de prueba un cliente de riesgo alto, uno medio y uno bajo."""
    cfg = art["cfg"]
    _, test = load_split(cfg)
    p = art["modelo"].predict_proba(test[columnas_modelo(cfg)])[:, 1]
    orden = pd.Series(p).sort_values(ascending=False).index
    elegidos = test.loc[[orden[0], orden[len(orden) // 2], orden[-1]]].reset_index(drop=True)
    resultado = predict_customers(elegidos, art)
    resumen = elegidos[["tenure", "Contract", "InternetService", "MonthlyCharges"]]
    return pd.concat([resultado, resumen], axis=1)


def main():
    parser = argparse.ArgumentParser(description="Predicción de abandono de clientes Telco")
    grupo = parser.add_mutually_exclusive_group(required=True)
    grupo.add_argument("--demo", action="store_true", help="Predice 3 clientes de ejemplo del conjunto de prueba")
    grupo.add_argument("--csv", help="CSV con clientes nuevos")
    grupo.add_argument("--json", help="Un cliente en formato JSON")
    parser.add_argument("--salida", help="Archivo CSV donde guardar el resultado (solo con --csv)")
    args = parser.parse_args()

    art = load_artifacts()
    if args.demo:
        resultado = demo(art)
    elif args.csv:
        resultado = predict_customers(pd.read_csv(args.csv), art)
        if args.salida:
            resultado.to_csv(args.salida, index=False)
    else:
        resultado = predict_customers(pd.DataFrame([json.loads(args.json)]), art)
    print(resultado.to_string(index=False))
    print(f"\nModelo: {art['meta']['modelo_final']} | alerta = probabilidad >= umbral elegido con validación cruzada.")
    print("Uso permitido: priorizar revisión comercial. No tomar decisiones automáticas sobre una persona.")


if __name__ == "__main__":
    main()
