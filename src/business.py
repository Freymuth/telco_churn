"""Del modelo al negocio: ganancia acumulada, lift y simulación de campaña de retención.

IMPORTANTE: los costos, la tasa de éxito y el horizonte de valor son SUPUESTOS ILUSTRATIVOS
(config/config.yaml, sección `negocio`). El dataset no contiene esa información; deben validarse
con el área de retención antes de tomar decisiones.
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from .config import carpeta_imagenes, carpeta_modelos, carpeta_tablas, columnas_modelo, load_config
    from .data_prep import load_split
except ImportError:
    from config import carpeta_imagenes, carpeta_modelos, carpeta_tablas, columnas_modelo, load_config
    from data_prep import load_split


def tabla_deciles(y, p):
    """Clientes ordenados de mayor a menor riesgo, divididos en 10 grupos de igual tamaño."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)}).sort_values("p", ascending=False).reset_index(drop=True)
    df["decil"] = np.floor(np.arange(len(df)) * 10 / len(df)).astype(int) + 1
    t = df.groupby("decil").agg(clientes=("y", "size"), abandonos=("y", "sum"), tasa_abandono=("y", "mean"),
                                prob_media=("p", "mean")).reset_index()
    t["lift"] = t["tasa_abandono"] / df["y"].mean()
    t["pct_abandonos_capturados_acum"] = t["abandonos"].cumsum() / df["y"].sum()
    t["pct_clientes_acum"] = t["clientes"].cumsum() / len(df)
    return t


def simular(df_test, p, umbral, cfg, tasa_exito=None):
    """Beneficio neto esperado de distintas estrategias de contacto (supuestos ilustrativos).

    Modelo de costos (por cliente contactado, horizonte de `meses_valor` meses):
    - Costo de contacto fijo.
    - Con probabilidad `tasa_exito` el cliente acepta la oferta con descuento.
    - Si iba a abandonar (verdadero positivo) y acepta: se retiene -> ingreso con descuento.
    - Si NO iba a abandonar (falso positivo) y acepta: se pierde el descuento (ingreso que ya tenía).
    Por eso contactar sin focalizar tiene un costo real: los falsos positivos también reciben la oferta.
    """
    n = cfg["negocio"]
    tasa = n["tasa_exito_retencion"] if tasa_exito is None else tasa_exito
    desc = n["descuento_oferta"]
    d = df_test.assign(p=p).sort_values("p", ascending=False).reset_index(drop=True)
    ingreso = d["MonthlyCharges"].to_numpy() * n["meses_valor"]
    y = d[cfg["datos"]["objetivo"]].to_numpy()
    estrategias = {"Sin intervención": np.zeros(len(d), bool), "Contactar a todos": np.ones(len(d), bool),
                   f"Modelo (prob. ≥ {umbral:.2f})": (d["p"] >= umbral).to_numpy()}
    for frac in n["porcentajes_top"]:
        mask = np.zeros(len(d), bool)
        mask[: int(round(frac * len(d)))] = True
        estrategias[f"Top {int(frac * 100)}% de riesgo"] = mask
    filas = []
    for nombre, mask in estrategias.items():
        tp, fp = mask & (y == 1), mask & (y == 0)
        contactados = int(mask.sum())
        ganancia_tp = float((ingreso[tp] * (1 - desc)).sum())      # ingresos de clientes retenidos (con descuento)
        costo_fp = float((ingreso[fp] * desc).sum())              # descuento regalado a quienes se quedaban igual
        costo_contacto = n["costo_contacto"] * contactados
        beneficio = tasa * (ganancia_tp - costo_fp) - costo_contacto
        neto_por_exito = ganancia_tp - costo_fp
        filas.append({"estrategia": nombre, "contactados": contactados, "abandonos_alcanzados": int(tp.sum()),
                      "falsos_positivos": int(fp.sum()),
                      "pct_abandonos_alcanzados": tp.sum() / y.sum(),
                      "precision": tp.sum() / contactados if contactados else np.nan,
                      "costo_contacto_total": costo_contacto,
                      "clientes_retenidos_esperados": tasa * int(tp.sum()),
                      "beneficio_neto": beneficio,
                      "tasa_exito_equilibrio": costo_contacto / neto_por_exito if neto_por_exito > 0 else np.nan})
    return pd.DataFrame(filas)


def metricas_por_grupo(test, p, umbral, cfg, variables=("gender", "SeniorCitizen")):
    """Revisión de equidad: desempeño del modelo por grupo (género, adulto mayor)."""
    y = test[cfg["datos"]["objetivo"]].to_numpy()
    pred = p >= umbral
    filas = []
    for var in variables:
        for valor in sorted(test[var].unique()):
            m = (test[var] == valor).to_numpy()
            tp, fp, fn = (pred & (y == 1) & m).sum(), (pred & (y == 0) & m).sum(), ((~pred) & (y == 1) & m).sum()
            tn = ((~pred) & (y == 0) & m).sum()
            filas.append({"variable": var, "grupo": valor, "clientes": int(m.sum()),
                          "tasa_abandono_real": y[m].mean(), "tasa_alerta": pred[m].mean(),
                          "recall": tp / (tp + fn) if tp + fn else np.nan,
                          "precision": tp / (tp + fp) if tp + fp else np.nan,
                          "tasa_falsos_positivos": fp / (fp + tn) if fp + tn else np.nan})
    return pd.DataFrame(filas)


def run_business(cfg=None, verbose=True):
    cfg = cfg or load_config()
    d, n = cfg["datos"], cfg["negocio"]
    tab, img, modelos = carpeta_tablas(cfg, "negocio"), carpeta_imagenes(cfg), carpeta_modelos(cfg)
    meta = json.loads((modelos / "metadata.json").read_text(encoding="utf-8"))
    final = meta["modelo_final"]
    modelo = joblib.load(modelos / f"modelo_{final}.joblib")
    segmentador = joblib.load(modelos / "segmentador_kmeans.joblib")
    _, test = load_split(cfg)
    cols = columnas_modelo(cfg)
    p = modelo.predict_proba(test[cols])[:, 1]
    umbral = meta["umbrales"][final]
    y = test[d["objetivo"]].to_numpy()

    # 1) Deciles, ganancia acumulada y lift
    deciles = tabla_deciles(y, p)
    deciles.to_csv(tab / "deciles_riesgo.csv", index=False)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    x = np.r_[0, deciles["pct_clientes_acum"]]
    ax1.plot(x, np.r_[0, deciles["pct_abandonos_capturados_acum"]], marker="o", color="#c1121f", label=f"Modelo ({final})")
    ax1.plot([0, 1], [0, 1], "k--", label="Contacto aleatorio")
    ax1.set(title="Ganancia acumulada (test)", xlabel="% de clientes contactados (de mayor a menor riesgo)",
            ylabel="% de abandonos alcanzados"); ax1.legend()
    ax2.bar(deciles["decil"], deciles["lift"], color="#2a6f97")
    ax2.axhline(1, color="k", ls="--", lw=1)
    ax2.set(title="Lift por decil de riesgo (1 = más riesgoso)", xlabel="Decil", ylabel="Tasa del decil / tasa global")
    ax2.set_xticks(deciles["decil"])
    fig.tight_layout(); fig.savefig(img / "17_ganancia_y_lift.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 2) Simulación con supuestos ilustrativos + sensibilidad a la tasa de éxito
    sim = simular(test, p, umbral, cfg)
    sim.to_csv(tab / "simulacion_estrategias.csv", index=False)
    sens = []
    for tasa in n["tasas_sensibilidad"]:
        s = simular(test, p, umbral, cfg, tasa_exito=tasa)
        s["tasa_exito"] = tasa
        sens.append(s[["estrategia", "tasa_exito", "beneficio_neto"]])
    sens = pd.concat(sens)
    sens.to_csv(tab / "sensibilidad_tasa_exito.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for nombre, g in sens.groupby("estrategia", sort=False):
        if nombre == "Sin intervención":
            continue
        ax.plot(g["tasa_exito"], g["beneficio_neto"], marker="o", label=nombre)
    ax.axhline(0, color="k", lw=1)
    ax.set(title="Beneficio neto simulado según la tasa de éxito de retención\n(supuestos ilustrativos)",
           xlabel="Tasa de éxito de retención", ylabel="Beneficio neto (USD, test)")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(img / "18_simulacion_beneficio.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 3) Cruce segmento K-Means x alerta del modelo
    nombres = {0: "Segmento A", 1: "Segmento B", 2: "Segmento C"}
    seg = segmentador.predict(test, cols)
    cruce = pd.DataFrame({"segmento": [nombres.get(s, f"Segmento {s}") for s in seg], "y": y, "p": p,
                          "alerta": p >= umbral}).groupby("segmento").agg(
        clientes=("y", "size"), tasa_abandono_real=("y", "mean"), prob_media_modelo=("p", "mean"),
        pct_con_alerta=("alerta", "mean")).reset_index()
    cruce.to_csv(tab / "segmento_vs_alerta.csv", index=False)

    equidad = metricas_por_grupo(test, p, umbral, cfg)
    equidad.to_csv(tab / "equidad_por_grupo.csv", index=False)

    if verbose:
        print(equidad.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(deciles.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(sim.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
        print(cruce.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return {"deciles": deciles, "simulacion": sim, "sensibilidad": sens, "cruce": cruce, "equidad": equidad, "umbral": umbral,
            "modelo": final}


def main():
    run_business()


if __name__ == "__main__":
    main()
