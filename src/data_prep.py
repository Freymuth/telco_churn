"""Limpieza, preprocesamiento y división train/test (fase 'Preparación' de CRISP-DM)."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from .config import carpeta_tablas, columnas_modelo, load_config, ruta
except ImportError:  # ejecución directa del archivo
    from config import carpeta_tablas, columnas_modelo, load_config, ruta


def clean_data(df, cfg):
    """Corrige formatos sin perder clientes válidos.

    - Normaliza nombres de columnas.
    - `TotalCharges` llega como texto por 11 espacios vacíos; esos clientes tienen
      tenure = 0 (aún no acumulan cargos), por lo que se imputan con 0.
    - Crea el objetivo binario `ChurnValue` (Yes = 1, No = 0).
    """
    d = cfg["datos"]
    clean = df.copy()
    clean.columns = clean.columns.str.strip()
    clean["TotalCharges"] = pd.to_numeric(clean["TotalCharges"], errors="coerce")
    nuevos = clean["TotalCharges"].isna() & clean["tenure"].eq(0)
    clean.loc[nuevos, "TotalCharges"] = 0
    clean = clean.dropna().drop_duplicates(subset=d["id"]).reset_index(drop=True)
    clean["SeniorCitizen"] = clean["SeniorCitizen"].astype("int8")
    clean[d["objetivo"]] = clean[d["objetivo_original"]].map({"No": 0, "Yes": 1}).astype("int8")
    return clean


def validate_data(df, cfg, filas_originales):
    """Comprobaciones de calidad posteriores a la limpieza."""
    d = cfg["datos"]
    assert len(df) == filas_originales, "Se perdieron clientes durante la limpieza"
    assert df[d["id"]].is_unique
    assert not df.isna().any().any()
    assert df["tenure"].between(0, 72).all()
    assert df["MonthlyCharges"].ge(0).all()
    assert df["TotalCharges"].ge(0).all()
    assert set(df[d["objetivo"]].unique()) == {0, 1}


def build_preprocessor(cfg):
    """Escalado de numéricas + One-Hot de categóricas.

    Se usa siempre dentro de un Pipeline, de modo que se ajuste solo con datos de
    entrenamiento (y con cada fold en validación cruzada): así no hay fuga de información.
    """
    d = cfg["datos"]
    return ColumnTransformer(
        [
            ("numeric", StandardScaler(), d["numericas"]),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), d["categoricas"]),
        ]
    )


def run_cleaning(cfg=None):
    cfg = cfg or load_config()
    raw = pd.read_csv(ruta(cfg, "raw"))
    clean = clean_data(raw, cfg)
    validate_data(clean, cfg, len(raw))
    resumen = pd.DataFrame(
        {
            "indicador": [
                "filas_originales", "filas_limpias", "nulos_visibles_originales",
                "totalcharges_vacios", "duplicados_customerid", "nulos_finales",
            ],
            "valor": [
                len(raw), len(clean), int(raw.isna().sum().sum()),
                int(pd.to_numeric(raw["TotalCharges"], errors="coerce").isna().sum()),
                int(raw[cfg["datos"]["id"]].duplicated().sum()), int(clean.isna().sum().sum()),
            ],
        }
    )
    salida = ruta(cfg, "limpio")
    salida.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(salida, index=False)
    resumen.to_csv(carpeta_tablas(cfg, "calidad") / "resumen_limpieza.csv", index=False)
    return raw, clean, resumen


def run_split(cfg=None):
    """División estratificada 80/20 ANTES de ajustar cualquier transformación."""
    cfg = cfg or load_config()
    d = cfg["datos"]
    df = pd.read_csv(ruta(cfg, "limpio"))
    train, test = train_test_split(
        df,
        test_size=cfg["division"]["test_size"],
        random_state=cfg["division"]["random_state"],
        stratify=df[d["objetivo"]],
    )
    train, test = train.reset_index(drop=True), test.reset_index(drop=True)
    columnas = [d["id"]] + columnas_modelo(cfg) + [d["objetivo_original"], d["objetivo"]]
    ruta(cfg, "train").parent.mkdir(parents=True, exist_ok=True)
    train[columnas].to_csv(ruta(cfg, "train"), index=False)
    test[columnas].to_csv(ruta(cfg, "test"), index=False)

    # Comprobación: el preprocesador ajustado solo con train transforma ambos conjuntos
    pre = build_preprocessor(cfg).fit(train[columnas_modelo(cfg)])
    nombres = pd.DataFrame({"variable_transformada": pre.get_feature_names_out()})
    carpeta = carpeta_tablas(cfg, "preprocesamiento")
    nombres.to_csv(carpeta / "variables_transformadas.csv", index=False)
    resumen = pd.DataFrame(
        {
            "conjunto": ["train", "test"],
            "filas": [len(train), len(test)],
            "porcentaje": [100 * len(train) / len(df), 100 * len(test) / len(df)],
            "tasa_abandono": [train[d["objetivo"]].mean(), test[d["objetivo"]].mean()],
        }
    )
    resumen.to_csv(carpeta / "resumen_division.csv", index=False)
    return train, test, pre, nombres, resumen


def load_split(cfg=None):
    cfg = cfg or load_config()
    return pd.read_csv(ruta(cfg, "train")), pd.read_csv(ruta(cfg, "test"))


def main():
    cfg = load_config()
    _, _, resumen = run_cleaning(cfg)
    print(resumen.to_string(index=False))
    _, _, _, nombres, division = run_split(cfg)
    print(division.to_string(index=False))
    print("Variables transformadas:", len(nombres))


if __name__ == "__main__":
    main()
