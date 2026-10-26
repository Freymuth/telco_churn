"""Análisis exploratorio (EDA): tablas y gráficos guardados en reports/tablas/eda e images/."""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

try:
    from .config import carpeta_imagenes, carpeta_tablas, load_config, ruta
except ImportError:
    from config import carpeta_imagenes, carpeta_tablas, load_config, ruta

VARIABLES_TABLA = ["Contract", "InternetService", "PaymentMethod", "TechSupport",
                   "OnlineSecurity", "SeniorCitizen", "gender"]
VARIABLES_SERVICIOS = ["OnlineSecurity", "TechSupport", "OnlineBackup", "DeviceProtection",
                       "StreamingTV", "StreamingMovies", "PaperlessBilling", "Partner", "Dependents"]


def churn_table(df, column, target="ChurnValue"):
    return (
        df.groupby(column, observed=False)[target]
        .agg(clientes="size", abandonos="sum", tasa_abandono="mean")
        .reset_index()
        .sort_values("tasa_abandono", ascending=False)
    )


def _guardar(path):
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()


def _pct(ax, eje="y"):
    formato = lambda v, _: f"{v:.0%}"
    (ax.yaxis if eje == "y" else ax.xaxis).set_major_formatter(formato)


def run_eda(cfg=None):
    cfg = cfg or load_config()
    obj = cfg["datos"]["objetivo"]
    df = pd.read_csv(ruta(cfg, "limpio"))
    img, tab = carpeta_imagenes(cfg), carpeta_tablas(cfg, "eda")
    sns.set_theme(style="whitegrid")
    azul, rojo = "#2a6f97", "#c1121f"
    tasa_global = df[obj].mean()

    general = df["Churn"].value_counts().rename_axis("Churn").reset_index(name="clientes")
    general["porcentaje"] = general["clientes"] / len(df)
    general.to_csv(tab / "churn_general.csv", index=False)

    tablas = {}
    for variable in VARIABLES_TABLA:
        tablas[variable] = churn_table(df, variable, obj)
        tablas[variable].to_csv(tab / f"churn_por_{variable}.csv", index=False)

    # 01 desbalance de clases
    plt.figure(figsize=(6.5, 4.2))
    ax = sns.barplot(data=general, x="Churn", y="clientes", hue="Churn",
                     palette={"No": azul, "Yes": rojo}, legend=False)
    ax.set(title="Clientes que permanecen (No) y abandonan (Yes)", xlabel="Abandono", ylabel="Clientes")
    for c in ax.containers:
        ax.bar_label(c)
    _guardar(img / "01_abandono_general.png")

    # 02 y 03 tasa por contrato / internet
    for nro, variable, titulo in [(2, "Contract", "contrato"), (3, "InternetService", "servicio de internet")]:
        orden = tablas[variable].sort_values("tasa_abandono")
        plt.figure(figsize=(7, 4.3))
        ax = sns.barplot(data=orden, x=variable, y="tasa_abandono", color=azul)
        ax.axhline(tasa_global, color=rojo, ls="--", lw=1, label=f"Tasa global {tasa_global:.1%}")
        ax.set(title=f"Tasa de abandono por {titulo}", xlabel=variable, ylabel="Tasa de abandono", ylim=(0, 0.55))
        _pct(ax)
        for c in ax.containers:
            ax.bar_label(c, labels=[f"{v:.1%}" for v in orden["tasa_abandono"]])
        ax.legend()
        _guardar(img / f"0{nro}_abandono_{'contrato' if nro == 2 else 'internet'}.png")

    # 04 y 05 numéricas por abandono
    for nro, col, titulo, nombre in [(4, "tenure", "Antigüedad (meses) según abandono", "antiguedad_abandono"),
                                     (5, "MonthlyCharges", "Cargo mensual según abandono", "cargo_mensual")]:
        plt.figure(figsize=(6.5, 4.3))
        ax = sns.boxplot(data=df, x="Churn", y=col, hue="Churn", palette={"No": azul, "Yes": rojo}, legend=False)
        ax.set(title=titulo, xlabel="Abandono", ylabel=col)
        _guardar(img / f"0{nro}_{nombre}.png")

    # 06 correlaciones
    numerico = df[["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", obj]].corr()
    numerico.to_csv(tab / "correlaciones.csv")
    plt.figure(figsize=(6.5, 5))
    sns.heatmap(numerico, annot=True, fmt=".2f", cmap="RdBu_r", center=0)
    plt.title("Correlación entre variables numéricas")
    _guardar(img / "06_correlaciones.png")

    # 07 abandono por tramo de antigüedad
    tramos = pd.cut(df["tenure"], bins=[-1, 6, 12, 24, 48, 72],
                    labels=["0-6", "7-12", "13-24", "25-48", "49-72"])
    por_tramo = df.groupby(tramos, observed=False)[obj].agg(clientes="size", tasa_abandono="mean").reset_index()
    por_tramo = por_tramo.rename(columns={"tenure": "tramo_meses"})
    por_tramo.to_csv(tab / "churn_por_tramo_antiguedad.csv", index=False)
    plt.figure(figsize=(7, 4.3))
    ax = sns.barplot(data=por_tramo, x="tramo_meses", y="tasa_abandono", color=azul)
    ax.set(title="Tasa de abandono por tramo de antigüedad", xlabel="Meses como cliente",
           ylabel="Tasa de abandono", ylim=(0, 0.6))
    _pct(ax)
    for c in ax.containers:
        ax.bar_label(c, labels=[f"{v:.1%}" for v in por_tramo["tasa_abandono"]])
    _guardar(img / "07_abandono_por_antiguedad.png")

    # 08 tasa de abandono según servicios (valor 'Yes' vs 'No')
    filas = []
    for variable in VARIABLES_SERVICIOS:
        for valor, grupo in df.groupby(variable):
            filas.append({"variable": variable, "valor": valor, "clientes": len(grupo),
                          "tasa_abandono": grupo[obj].mean()})
    servicios = pd.DataFrame(filas)
    servicios.to_csv(tab / "churn_por_servicios.csv", index=False)
    servicios["etiqueta"] = servicios["variable"] + " = " + servicios["valor"].astype(str)
    servicios = servicios.sort_values("tasa_abandono")
    plt.figure(figsize=(7.5, 7))
    ax = sns.barplot(data=servicios, y="etiqueta", x="tasa_abandono", color=azul)
    ax.axvline(tasa_global, color=rojo, ls="--", lw=1)
    ax.set(title="Tasa de abandono por servicio contratado (línea roja = global)",
           xlabel="Tasa de abandono", ylabel="")
    _pct(ax, "x")
    _guardar(img / "08_abandono_por_servicios.png")

    # 09 método de pago
    pago = tablas["PaymentMethod"].sort_values("tasa_abandono")
    plt.figure(figsize=(7.5, 4))
    ax = sns.barplot(data=pago, y="PaymentMethod", x="tasa_abandono", color=azul)
    ax.axvline(tasa_global, color=rojo, ls="--", lw=1)
    ax.set(title="Tasa de abandono por método de pago", xlabel="Tasa de abandono", ylabel="")
    _pct(ax, "x")
    _guardar(img / "09_abandono_por_pago.png")

    return df, tablas


def main():
    df, tablas = run_eda()
    print(f"Clientes: {len(df)} | tasa de abandono: {df['ChurnValue'].mean():.2%}")
    print(tablas["Contract"].to_string(index=False))


if __name__ == "__main__":
    main()
