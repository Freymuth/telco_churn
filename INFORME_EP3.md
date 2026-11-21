# Evaluación Parcial 3 · Predicción de abandono Telco

**Asignatura** MLY1101 Machine Learning · **Caso A** Telco Customer Churn

## Resumen ejecutivo

El 26,54 % de los 7.043 clientes del caso abandonó el servicio. El equipo de retención necesita identificar a quién contactar con una oferta limitada. La comparación incluye dos modelos individuales, dos ensambles supervisados y K-Means para segmentación.

Se seleccionó **Random Forest** con un umbral de **0,3617**, usando exclusivamente la validación de entrenamiento para elegir la configuración. En el conjunto de prueba histórico, detecta **267 de 374 abandonos** mediante **470 alertas**. Su recall es **71,39 %**, su precisión **56,81 %** y su ROC-AUC **0,845**. Bajo los supuestos de la simulación, focalizar con ese umbral produce **USD 44.623** de beneficio neto frente a **USD 25.912** al contactar a todos. La siguiente decisión es probar la campaña con un grupo de control y revisión humana.

## 1. Problema, objetivos y KPIs

El equipo busca aumentar la cobertura de abandonos con una carga de contactos viable. Se construye un ranking de riesgo, se traduce a un umbral de alerta, se explican perfiles mediante segmentación y se evalúa el impacto potencial y la equidad de la campaña.

| KPI | Meta | Resultado en prueba | Estado |
| --- | --- | --- | --- |
| Recall para detectar abandonos | ≥ 70 % | 71,39 % | Cumple |
| Precisión de las alertas | ≥ 53 % | 56,81 % | Cumple |
| ROC-AUC | ≥ 0,80 | 0,845 | Cumple |
| Lift del 10 % de mayor riesgo | ≥ 2,5 | 2,886 | Cumple |
| Beneficio de campaña frente a contactar a todos | Mayor beneficio simulado | USD 44.623 frente a USD 25.912 | Cumple en simulación |
| Reducción incremental del abandono | Positiva en piloto con control | Por medir | Pendiente |

## 2. Fuente, calidad y preparación

Se utilizó el [dataset Telco Customer Churn de IBM incluido en el proyecto](data/raw/Telco_Customer_Churn_Dataset.csv), entregado para el caso A. Contiene 7.043 registros, 21 columnas y 1.869 casos positivos. La etiqueta es `Churn` (Yes/No), convertida a 1/0. Los predictores describen servicios, contrato, facturación, antigüedad y atributos demográficos. El [diccionario](reports/diccionario_datos.md) documenta las variables y unidades.

- Los 11 valores vacíos de `TotalCharges` correspondían a clientes con antigüedad cero y se reemplazaron por 0. Se conservaron 7.043 filas, con identificadores únicos y sin nulos finales.
- La división estratificada y semilla 42 se fijaron antes de ajustar transformaciones. Entrenamiento tiene 5.634 filas y prueba 1.409, con aproximadamente 26,54 % de abandono en ambos conjuntos.
- Se excluyeron `customerID`, la etiqueta original y su codificación. El `Pipeline` estandariza numéricas y aplica One-Hot a las categorías. Las transformaciones se ajustan dentro de cada fold y los clientes de prueba reciben exclusivamente transformaciones ya ajustadas.

## 3. Análisis exploratorio

El abandono fue **42,7 %** en contratos mensuales, **11,3 %** en contratos anuales y **2,8 %** en contratos de dos años. En los primeros seis meses fue **52,9 %**. La fibra óptica registró **41,9 %** y el cheque electrónico **45,3 %**. Contrato, antigüedad y forma de pago ayudan a definir hipótesis de retención. Estos resultados describen asociaciones. Las [tablas de EDA](reports/tablas/eda/) conservan los tamaños de cada grupo.

![Abandono por tipo de contrato](images/02_abandono_contrato.png)

## 4. Metodología CRISP-DM

| Fase | Aplicación |
|---|---|
| Comprensión del negocio | Cobertura de abandonos, costo de contactos y capacidad de retención. |
| Comprensión de los datos | Calidad, prevalencia y patrones por antigüedad, contrato y servicio. |
| Preparación | Corrección de cargos, división estratificada y transformación dentro del Pipeline. |
| Modelado | Regresión logística, árbol individual, Random Forest, HistGradientBoosting y K-Means. |
| Evaluación | Validación anidada, prueba de referencia, sensibilidad económica y tasas de error por grupo. |
| Despliegue propuesto | Piloto aleatorio, revisión humana y seguimiento de retención, costo y equidad. |

## 5. Optimización y aportes de los ensambles (IE9 e IE10)

Se usó la misma división externa de **cinco folds estratificados** para cada modelo base y ajustado. Dentro de cada fold externo, `GridSearchCV` comparó configuraciones con **tres folds internos** y maximizó *average precision* (AP). La versión base conserva los parámetros iniciales del estimador del proyecto, incluidos la semilla y 160 árboles para Random Forest. Las rejillas variaron la regularización y ponderación para la regresión, la profundidad y tamaño de hoja para los árboles, y el número de rondas, hojas y regularización L2 para boosting.

| Modelo | AP base | AP ajustada | Cambio en AP | DE ajustada |
| --- | --- | --- | --- | --- |
| Regresión logística | 0,661 | 0,661 | -0,03 pp | 0,021 |
| Árbol individual | 0,381 | 0,628 | +24,75 pp | 0,030 |
| Random Forest | 0,609 | 0,663 | +5,31 pp | 0,020 |
| HistGradientBoosting | 0,647 | 0,661 | +1,40 pp | 0,026 |

El mayor aumento con el ajuste correspondió a **Árbol individual** (+24,75 pp). Frente al árbol individual ajustado, **Random Forest** obtuvo una diferencia de **+3,41 pp** en AP media externa y lo superó en 5 de 5 folds. **HistGradientBoosting** obtuvo **+3,30 pp** y lo superó en 5 de 5 folds. Random Forest promedia predicciones de árboles ajustados con muestreo *bootstrap* y subconjuntos de variables por división. Boosting agrega árboles de forma consecutiva para reducir el error del ensamble. La regresión logística permite comparar si la complejidad adicional de un ensamble se traduce en una mejora relevante.

**Configuración final de Random Forest** `{"max_depth": 8, "min_samples_leaf": 12}`. La [rejilla final](reports/tablas/ep3/rejillas_finales.csv), los [parámetros por fold](reports/tablas/ep3/ajuste_por_fold.csv) y los [resultados externos](reports/tablas/ep3/folds_externos.csv) permiten verificar las decisiones; DE es la desviación estándar entre folds, no un intervalo de confianza.

## 6. Generalización y prueba de referencia (IE11)

AP mide el desempeño del ranking para la clase de abandono. La referencia de AP sin capacidad de ordenar casos es la prevalencia de abandono, que en test es 0,265. La referencia de exactitud de predecir siempre permanencia es 73,46 %, con recall de 0 %. Se reportan precisión, recall, F1, ROC-AUC y la matriz de confusión para interpretar errores y costos.

| Modelo ajustado | AP | ROC-AUC | Precisión | Recall | F1 | Exactitud |
| --- | --- | --- | --- | --- | --- | --- |
| Regresión logística | 0,634 | 0,842 | 55,0 % | 70,1 % | 0,616 | 76,9 % |
| Árbol individual | 0,630 | 0,829 | 55,3 % | 71,4 % | 0,623 | 77,1 % |
| Random Forest | 0,657 | 0,845 | 56,8 % | 71,4 % | 0,633 | 78,0 % |
| HistGradientBoosting | 0,660 | 0,847 | 56,1 % | 68,7 % | 0,618 | 77,4 % |

La AP media externa del elegido fue **0,663** (DE **0,020**) y la AP en prueba fue **0,657**. La matriz suma 1.409 casos, con **832 verdaderos negativos**, **203 falsas alertas**, **107 abandonos omitidos** y **267 abandonos detectados**. La AP externa sirve para comparar configuraciones en entrenamiento. Las métricas del umbral en OOF describen el punto elegido sobre esas predicciones; la matriz de prueba mide su transferencia a la partición de referencia.

La validación anidada estima el desempeño de cada familia con el ajuste interno incluido. La comparación de familias reutiliza esas estimaciones, por lo que el máximo observado puede ser optimista. El conjunto de prueba coincide con el reportado en la Evaluación 2 y funciona como referencia histórica. Los datos carecen de fechas suficientes para validación temporal. Un periodo nuevo permitiría medir el desempeño fuera de la muestra y vigilar cambios de distribución.

## 7. Segmentación no supervisada

K-Means usa variables de clientes sin incluir `Churn` ni el identificador. Se evaluaron k de 2 a 8. Se eligió **k = 3** por el codo y su capacidad para distinguir tres perfiles, con silhouette aproximado de 0,249 frente a 0,251 con k = 2. Cinco semillas reprodujeron la partición con ARI de 1 en entrenamiento. La etiqueta se usa después del agrupamiento para caracterizar las tasas observadas en test.

| Segmento | Clientes en prueba | Abandono en prueba |
| --- | --- | --- |
| Segmento A | 312 | 8,0 % |
| Segmento B | 427 | 13,3 % |
| Segmento C | 670 | 43,6 % |

El grupo C concentra mayor abandono. El [perfil de los segmentos](reports/tablas/segmentacion/perfil_segmentos_train.csv) permite diseñar medidas para clientes de menor antigüedad y contrato mensual. La separación es moderada y los grupos apoyan el análisis comercial.

## 8. Selección y uso para retención (IE12)

Se eligió el umbral de cada modelo maximizando la precisión con recall ≥ 70 % en predicciones externas agrupadas. Se priorizó llegar al mínimo de precisión de 53 % y luego se comparó la AP media externa. **Random Forest** quedó primero bajo esa regla. Su precisión y recall en entrenamiento al umbral escogido fueron 57,91 % y 70,03 %, respectivamente. La prueba permite contrastar los KPIs sin modificar la elección.

HistGradientBoosting obtuvo la AP y el ROC-AUC más altos en la prueba histórica. Su umbral fijado en entrenamiento alcanzó 68,72 % de recall en prueba, bajo la meta comercial de 70 %. El Random Forest de EP3 tuvo una AP ligeramente superior a la del Random Forest histórico de EP2 (0,657 frente a 0,650), con precisión y recall de alerta ligeramente inferiores a los de EP2. La mejora debe interpretarse por métrica.

- **Capacidad limitada.** Priorizar el 20 % de mayor riesgo implica 282 contactos y alcanza 191 de los 374 abandonos en test.
- **Simulación.** USD 5 por contacto, 30 % de aceptación, 20 % de descuento y horizonte de 12 meses. El costo del descuento se aplica a quienes lo aceptan. Las [estrategias](reports/tablas/ep3/campanas.csv) y la [sensibilidad](reports/tablas/ep3/sensibilidad.csv) muestran cómo varían los resultados.
- **Sesgos y privacidad.** La tasa de falsas alertas es 41,9 % en adultos mayores y 16,6 % en los demás clientes. Se revisan tamaños y tasas por edad y género en la [tabla de equidad](reports/tablas/ep3/equidad.csv). Usar la salida solo como apoyo a retención, con acceso restringido y revisión humana. Los puntajes carecen de calibración formal y los patrones del EDA no establecen causalidad.
- **Piloto.** Dentro de una población elegible, asignar aleatoriamente oferta frente a atención habitual. Medir abandono a un plazo acordado, costo por retención incremental, falsos positivos por grupo y capacidad efectiva de contacto.

## 9. Evidencia por indicador

| Criterio de la pauta | Peso | Evidencia |
|---|---:|---|
| IE9 · Optimización de hiperparámetros | 20 % | Rejillas y cambios base/ajustado en la sección 5. |
| IE10 · Técnicas de ensamble | 30 % | Random Forest, boosting y contraste con árbol individual en la sección 5. |
| IE11 · Capacidad de generalización | 20 % | CV anidada, AP externa y prueba en la sección 6. |
| IE12 · Solución analítica óptima | 30 % | Regla de elección, KPIs, campaña, sesgos y piloto en las secciones 1 y 8. |

La pauta presenta el **80 % como nivel de logro de cada indicador**. Un 80 % en los cuatro indicadores produce un 80 % ponderado. Si los demás quedan en 80 %, alcanzar 100 % en uno de los indicadores de 30 % lleva el total a 86 %. El puntaje depende de la evaluación docente y de la defensa individual. El [guion de defensa](DEFENSA_EP3.md) distribuye los diez minutos y prepara preguntas cruzadas.

## 10. Reproducción

Desde la carpeta del proyecto, crear un entorno con Python 3.14, instalar `requirements.txt` y ejecutar todas las celdas de [EP3_Telco_Churn.ipynb](notebooks/EP3_Telco_Churn.ipynb). Alternativa de consola tras instalar dependencias:

```bash
python -m src.ep3
```

El cálculo de cinco folds externos con ajuste interno tarda varios minutos. La ejecución incluida usó scikit-learn 1.8.0, pandas 3.0.6, NumPy 2.5.5 y SciPy 1.18.1. El dataset fuente está en `data/raw/`, la configuración en `config/`, las figuras en `images/`, las tablas EP3 en `reports/tablas/ep3/` y el modelo ganador en `models/modelo_EP3.joblib`. La [ficha de selección](reports/tablas/ep3/seleccion.json) contiene el umbral y los predictores.
