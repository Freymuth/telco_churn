"""Aprendizaje NO supervisado: segmentación de clientes con K-Means.

- El modelo se ajusta SIN la variable `Churn`; la etiqueta se usa solo después para describir segmentos.
- Se evalúan varios k (silhouette, inercia, Davies-Bouldin) y se justifica el k final.
- Se compara con clustering jerárquico (Ward) y se mide la estabilidad entre semillas (ARI).
- Los segmentos se numeran de MENOR a MAYOR tasa de abandono en train, para que los ids sean estables.
"""
import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score

try:
    from .config import carpeta_imagenes, carpeta_modelos, carpeta_tablas, columnas_modelo, load_config, ruta
    from .data_prep import build_preprocessor, load_split
except ImportError:
    from config import carpeta_imagenes, carpeta_modelos, carpeta_tablas, columnas_modelo, load_config, ruta
    from data_prep import build_preprocessor, load_split

ETIQUETAS = ["A", "B", "C", "D", "E", "F", "G", "H"]


def perfilar(df, segmento, objetivo):
    """Tabla de perfil por segmento (porcentajes sobre el total del segmento)."""
    d = df.copy()
    d["segmento"] = segmento
    d["_mensual"] = d["Contract"].eq("Month-to-month")
    d["_fibra"] = d["InternetService"].eq("Fiber optic")
    d["_sin_internet"] = d["InternetService"].eq("No")
    d["_soporte"] = d["TechSupport"].eq("Yes")
    d["_seguridad"] = d["OnlineSecurity"].eq("Yes")
    d["_cheque"] = d["PaymentMethod"].eq("Electronic check")
    d["_mayor"] = d["SeniorCitizen"].eq(1)
    tabla = d.groupby("segmento").agg(
        clientes=(objetivo, "size"),
        tasa_abandono=(objetivo, "mean"),
        antiguedad_prom=("tenure", "mean"),
        cargo_mensual_prom=("MonthlyCharges", "mean"),
        pct_contrato_mensual=("_mensual", "mean"),
        pct_fibra=("_fibra", "mean"),
        pct_sin_internet=("_sin_internet", "mean"),
        pct_soporte_tecnico=("_soporte", "mean"),
        pct_seguridad_online=("_seguridad", "mean"),
        pct_cheque_electronico=("_cheque", "mean"),
        pct_adulto_mayor=("_mayor", "mean"),
    )
    tabla.insert(1, "porcentaje", tabla["clientes"] / tabla["clientes"].sum())
    return tabla.reset_index()


class Segmentador:
    """Preprocesador + K-Means + reordenamiento de ids por tasa de abandono."""

    def __init__(self, preprocesador, kmeans, orden):
        self.preprocesador, self.kmeans, self.orden = preprocesador, kmeans, orden  # orden: id crudo -> id final

    def predict(self, df, cols):
        crudo = self.kmeans.predict(self.preprocesador.transform(df[cols]))
        return np.array([self.orden[c] for c in crudo])


def run_segmentation(cfg=None, verbose=True):
    cfg = cfg or load_config()
    sg, d = cfg["segmentacion"], cfg["datos"]
    obj, cols = d["objetivo"], columnas_modelo(cfg)
    train, test = load_split(cfg)
    img, tab = carpeta_imagenes(cfg), carpeta_tablas(cfg, "segmentacion")
    semilla = cfg["division"]["random_state"]

    pre = build_preprocessor(cfg).fit(train[cols])           # solo con train
    X_train, X_test = pre.transform(train[cols]), pre.transform(test[cols])

    # 1) Selección de k
    filas = []
    for k in range(sg["k_min"], sg["k_max"] + 1):
        km = KMeans(n_clusters=k, n_init=sg["n_init"], random_state=semilla).fit(X_train)
        filas.append({"k": k, "silhouette": silhouette_score(X_train, km.labels_), "inercia": km.inertia_,
                      "davies_bouldin": davies_bouldin_score(X_train, km.labels_),
                      "tamano_cluster_menor": int(np.bincount(km.labels_).min())})
    evaluacion = pd.DataFrame(filas)
    evaluacion.to_csv(tab / "evaluacion_k.csv", index=False)
    k_max_sil = int(evaluacion.loc[evaluacion["silhouette"].idxmax(), "k"])
    k = sg["k_final"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.plot(evaluacion["k"], evaluacion["inercia"], marker="o", color="#2a6f97")
    ax1.axvline(k, color="#c1121f", ls="--", label=f"k final = {k}")
    ax1.set(title="Método del codo (inercia)", xlabel="k", ylabel="Inercia"); ax1.legend()
    ax2.plot(evaluacion["k"], evaluacion["silhouette"], marker="o", color="#2a6f97")
    ax2.axvline(k, color="#c1121f", ls="--", label=f"k final = {k}")
    ax2.set(title="Silhouette promedio", xlabel="k", ylabel="Silhouette"); ax2.legend()
    for ax in (ax1, ax2):
        ax.set_xticks(evaluacion["k"])
    fig.tight_layout(); fig.savefig(img / "14_seleccion_k.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 2) Modelo final y reordenamiento de ids por tasa de abandono (menor -> mayor)
    km = KMeans(n_clusters=k, n_init=sg["n_init"], random_state=semilla).fit(X_train)
    tasa_cruda = pd.Series(train[obj].to_numpy()).groupby(km.labels_).mean().sort_values()
    orden = {int(crudo): nuevo for nuevo, crudo in enumerate(tasa_cruda.index)}
    seg = Segmentador(pre, km, orden)
    seg_train = np.array([orden[c] for c in km.labels_])
    seg_test = seg.predict(test, cols)
    nombres = {i: f"Segmento {ETIQUETAS[i]}" for i in range(k)}

    perfil_train = perfilar(train, seg_train, obj)
    perfil_train["segmento"] = perfil_train["segmento"].map(nombres)
    perfil_train.to_csv(tab / "perfil_segmentos_train.csv", index=False)
    validacion = (pd.DataFrame({"segmento": seg_test, "abandono": test[obj].to_numpy()})
                  .groupby("segmento")["abandono"].agg(clientes="size", tasa_abandono="mean").reset_index())
    validacion["segmento"] = validacion["segmento"].map(nombres)
    validacion.to_csv(tab / "validacion_segmentos_test.csv", index=False)

    # 3) Visualización PCA (ajustada con train)
    pca = PCA(n_components=2, random_state=semilla).fit(X_train)
    Z = pca.transform(X_train)
    rng = np.random.default_rng(semilla)
    idx = rng.choice(len(Z), size=min(3000, len(Z)), replace=False)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    paleta = sns.color_palette("Set2", k)
    for i in range(k):
        m = idx[seg_train[idx] == i]
        ax1.scatter(Z[m, 0], Z[m, 1], s=9, alpha=0.6, color=paleta[i], label=nombres[i])
    ax1.set(title="Segmentos K-Means en el plano PCA (train)",
            xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.0%} de la varianza)",
            ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
    ax1.legend(markerscale=2)
    ab = train[obj].to_numpy()[idx]
    ax2.scatter(Z[idx, 0], Z[idx, 1], s=9, alpha=0.6, c=np.where(ab == 1, "#c1121f", "#2a6f97"))
    ax2.set(title="Mismo plano coloreado por abandono real\n(rojo = abandona; solo para interpretar)",
            xlabel="PC1", ylabel="PC2")
    fig.tight_layout(); fig.savefig(img / "15_segmentos_pca.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 4) Mapa de calor del perfil (valor del segmento / valor global)
    num = perfil_train.set_index("segmento").drop(columns=["clientes", "porcentaje"])
    global_prom = pd.Series({
        "tasa_abandono": train[obj].mean(), "antiguedad_prom": train["tenure"].mean(),
        "cargo_mensual_prom": train["MonthlyCharges"].mean(),
        "pct_contrato_mensual": train["Contract"].eq("Month-to-month").mean(),
        "pct_fibra": train["InternetService"].eq("Fiber optic").mean(),
        "pct_sin_internet": train["InternetService"].eq("No").mean(),
        "pct_soporte_tecnico": train["TechSupport"].eq("Yes").mean(),
        "pct_seguridad_online": train["OnlineSecurity"].eq("Yes").mean(),
        "pct_cheque_electronico": train["PaymentMethod"].eq("Electronic check").mean(),
        "pct_adulto_mayor": train["SeniorCitizen"].eq(1).mean()})
    relativo = num.div(global_prom)
    fig, ax = plt.subplots(figsize=(9, 3 + 0.3 * k))
    sns.heatmap(relativo.T, annot=num.T, fmt=".2f", cmap="RdBu_r", center=1, vmin=0, vmax=2, ax=ax,
                cbar_kws={"label": "Valor del segmento / valor global"})
    ax.set(title="Perfil de los segmentos (números = valor real; color = relativo al promedio)", xlabel="", ylabel="")
    fig.tight_layout(); fig.savefig(img / "16_perfil_segmentos.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 5) Comparación con clustering jerárquico y estabilidad entre semillas
    ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(X_train)
    comparacion = pd.DataFrame([{
        "metodo": "K-Means", "k": k, "silhouette": silhouette_score(X_train, km.labels_)}, {
        "metodo": "Jerárquico (Ward)", "k": k, "silhouette": silhouette_score(X_train, ward.labels_)}])
    comparacion["ARI_vs_KMeans"] = [1.0, adjusted_rand_score(km.labels_, ward.labels_)]
    comparacion.to_csv(tab / "comparacion_metodos.csv", index=False)
    estabilidad = []
    for s in sg["semillas_estabilidad"]:
        otro = KMeans(n_clusters=k, n_init=sg["n_init"], random_state=s).fit(X_train)
        estabilidad.append({"semilla": s, "ARI_vs_modelo_final": adjusted_rand_score(km.labels_, otro.labels_),
                            "silhouette": silhouette_score(X_train, otro.labels_)})
    pd.DataFrame(estabilidad).to_csv(tab / "estabilidad_semillas.csv", index=False)

    joblib.dump(seg, carpeta_modelos(cfg) / "segmentador_kmeans.joblib", compress=3)
    if verbose:
        print("k con mayor silhouette:", k_max_sil, "| k final:", k)
        print(evaluacion.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(perfil_train.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(validacion.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(comparacion.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(pd.DataFrame(estabilidad).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return {"evaluacion": evaluacion, "perfil": perfil_train, "validacion": validacion,
            "comparacion": comparacion, "estabilidad": pd.DataFrame(estabilidad), "k_max_sil": k_max_sil}


def main():
    # Se importa por nombre de paquete para que joblib guarde la clase como `src.segmentation.Segmentador`
    from src.segmentation import run_segmentation as ejecutar
    ejecutar()


if __name__ == "__main__":
    main()
