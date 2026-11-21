# Guía de defensa (10 minutos + preguntas cruzadas)

> La evaluación es **individual** y se pueden hacer preguntas de **cualquier parte** del proyecto. Todos los integrantes deben poder explicar todo lo de este documento.

## 1. Guion sugerido de 10 minutos

| Min | Tema | Qué mostrar |
|---|---|---|
| 0:00–1:00 | **Problema, objetivos y KPIs** | Pregunta de negocio; 26,5 % de abandono; KPIs (recall ≥ 70 %, precisión ≥ 53 %, ROC-AUC ≥ 0,80). |
| 1:00–3:00 | **EDA** | Imágenes 02, 03, 07 y 08: contrato, internet, antigüedad, servicios. Dos o tres cifras clave. |
| 3:00–4:00 | **Preparación** | División 80/20 estratificada, `Pipeline` (escalado + One-Hot), sin fuga de datos. |
| 4:00–6:30 | **Modelos supervisados** | `GridSearchCV`, umbral por CV, tabla de métricas, curvas (imagen 10), importancia (imagen 12). |
| 6:30–8:00 | **K-Means** | Elección de k = 3 (imagen 14), perfiles (imagen 16), validación en test. |
| 8:00–9:30 | **Negocio** | Lift/ganancia (imagen 17), simulación (imagen 18), 3–4 recomendaciones. |
| 9:30–10:00 | **Limitaciones y cierre** | Equidad en adultos mayores, necesidad de piloto con grupo de control. |

## 2. Cifras que debes saber de memoria

- 7.043 clientes, 21 columnas, **26,54 %** abandona. División 5.634 train / 1.409 test.
- Contrato mensual **42,7 %**; 1 año 11,3 %; 2 años 2,8 %. Fibra **41,9 %**. Primeros 6 meses **52,9 %**. Cheque electrónico **45,3 %**.
- **Random Forest** (umbral 0,569): ROC-AUC **0,844**, recall **0,717**, precisión **0,574**, F1 0,637. **Regresión logística** (umbral 0,612): ROC-AUC 0,842, recall 0,701, precisión 0,546.
- Mejores hiperparámetros: RL `C = 1`; RF `min_samples_leaf = 20`, `max_depth = None`, 300 árboles.
- K-Means **k = 3**: silhouette 0,249; segmentos con **7 % / 16 % / 44 %** de abandono (21,5 % / 34,0 % / 44,5 % de los clientes).
- Top 20 % de riesgo → **50 %** de los abandonos; top 10 % → 29 %, lift 2,9.
- Simulación (supuestos ilustrativos): modelo **USD 45.096** vs contactar a todos **USD 25.912**.

## 3. Preguntas probables y cómo responderlas

### Metodología y datos
**¿Cómo aplicaron CRISP-DM?** Seis fases: negocio (problema/KPIs), datos (calidad y EDA), preparación (limpieza, split, Pipeline), modelado (2 supervisados + K-Means), evaluación (métricas, negocio, equidad) y despliegue (no se despliega; se entrega `predict.py` y recomendaciones para un piloto). Es iterativo: el desbalance y la multicolinealidad del EDA condicionaron métricas e interpretación.

**¿Qué problema tenía el dataset?** `TotalCharges` venía como texto por 11 espacios en blanco. Eran clientes con `tenure = 0`, así que se imputó 0 y se conservaron los 7.043 clientes.

**¿Por qué no usaron `customerID`?** Solo identifica al cliente; incluirlo permitiría memorizar y no generaliza.

**¿Qué es fuga de información y cómo la evitaron?** Usar datos de test (o del futuro) al entrenar. Dividimos antes de transformar, y el escalado/One-Hot está dentro de un `Pipeline`, ajustado solo con train y refit en cada fold. El umbral se elige con predicciones fuera de fold en train y el test se usa una sola vez.

**¿Por qué estratificar y por qué escalar?** Estratificar mantiene 26,5 % de abandono en ambos conjuntos. El escalado importa para regresión logística y K-Means (sensibles a la escala); Random Forest no lo necesita pero no se perjudica.

### Modelos supervisados
**¿Por qué estos dos modelos?** Regresión logística: línea base lineal e interpretable. Random Forest: capta no linealidades e interacciones (contrato × antigüedad). Ambos con `class_weight` por el desbalance.

**¿Cómo eligieron los hiperparámetros?** `GridSearchCV` con 5 folds estratificados solo en train, optimizando *average precision*. `min_samples_leaf = 20` quedó en el borde de la rejilla: se podría ampliar.

**¿Por qué no basta el accuracy?** Con 26,5 % de abandono, predecir siempre «permanece» da 73,5 % de accuracy y recall 0. Por eso usamos recall, precisión, F1, ROC-AUC y average precision.

La [guía de defensa de la Evaluación 3](DEFENSA_EP3.md) contiene el guion actualizado y las preguntas sobre ensambles y validación anidada.

**¿Qué es el umbral y por qué 0,569?** Es la probabilidad desde la cual marcamos «abandona». Buscamos la mayor precisión con **recall ≥ 70 %** usando predicciones fuera de fold; así no hacemos trampa con el test.

**Expliquen la matriz de confusión.** RF: 836 VN, 199 FP, 106 FN, 268 VP. Los FP reciben una oferta que quizá no necesitaban; los FN son clientes que se pierden sin aviso.

**¿ROC-AUC vs average precision?** ROC-AUC: probabilidad de que un abandonador reciba más riesgo que un no abandonador (0,844). Average precision resume la curva precisión-recall y es más exigente con clases desbalanceadas (0,650 vs 0,265 al azar).

**¿Cuál modelo eligieron y por qué?** Random Forest, por average precision fuera de fold en entrenamiento (0,658 vs 0,657). La evaluación posterior en test obtuvo average precision de 0,650 para Random Forest y 0,633 para la regresión logística.

**¿Por qué `MonthlyCharges` tiene coeficiente negativo si los que se van pagan más?** Multicolinealidad: el cargo depende de los servicios y la antigüedad; controlando por ellos, el efecto marginal cambia. Los coeficientes no se leen aislados ni como causalidad.

**¿Hay señales de sobreajuste?** El ROC-AUC fue 0,847 en las predicciones fuera de fold y 0,844 en test. Los hiperparámetros ya se habían elegido con todo train, por lo que el resultado fuera de fold puede ser optimista. `min_samples_leaf = 20` limita la complejidad de los árboles.

### K-Means
**¿Por qué k = 3?** Silhouette de k = 2 y k = 3 casi iguales (0,251 vs 0,249), codo en k = 3 y valor de negocio: con k = 2 solo se separa «sin internet»; con k = 3 el resto se divide en grupos con 16 % y 44 % de abandono. Davies-Bouldin favorece a k = 2; lo reconocemos.

**¿Usaron `Churn` para segmentar?** No. Se ajusta sin la etiqueta; el abandono solo se usa después para describir.

**¿Qué tan buena es la segmentación?** Separación moderada (silhouette ≈ 0,25), pero estable (ARI = 1,0 con 5 semillas), generaliza a test (8,0 % / 13,3 % / 43,6 %) y concuerda moderadamente con Ward (ARI 0,71).

**¿Para qué sirve la PCA?** Solo visualiza en 2D (explica ≈ 45 % de la varianza); no prueba la separación.

### Negocio, ética y limitaciones
**¿Qué recomendarían?** Reforzar los primeros 6 meses, incentivar contrato anual, revisar fibra óptica, ofrecer soporte técnico de prueba y promover débito automático. Siempre validando con A/B porque son asociaciones.

**¿De dónde salen los USD?** La simulación supone USD 5 por contacto, 30 % de aceptación, 20 % de descuento y un horizonte de 12 meses. Con 5 % de aceptación, contactar a todos arroja una pérdida simulada de USD 1.552, mientras que focalizar con Random Forest arroja un beneficio simulado de USD 5.570.

**¿Qué riesgos éticos hay?** Los adultos mayores reciben más alertas (59 % vs 28 %) y más falsos positivos (41 % vs 16 %). Por eso la salida es una priorización con revisión humana, y se recomienda evaluar umbrales por grupo.

**¿Qué limitaciones tiene?** Sin variable temporal (no hay validación fuera de periodo), supuestos económicos, asociaciones no causales, separación moderada de segmentos, probabilidades sin calibrar y pocos adultos mayores en test (222).

**¿Qué harían distinto con más tiempo?** Gradient boosting y calibración, validación temporal, umbrales por grupo, y un piloto con grupo de control para medir la reducción real del abandono.

## 4. Preguntas sobre el código

| Archivo | Qué hace |
|---|---|
| `config/config.yaml` | Rutas, semilla, rejillas, k final y supuestos de negocio en un solo lugar. |
| `src/data_prep.py` | `clean_data`, `validate_data`, `build_preprocessor` (ColumnTransformer) y `run_split`. |
| `src/train.py` | Pipeline + `GridSearchCV`, OOF con `cross_val_predict`, `choose_threshold`, métricas, curvas, importancias. |
| `src/segmentation.py` | K-Means para k = 2…8, reordenamiento de segmentos, PCA, Ward, estabilidad por semillas. |
| `src/business.py` | Deciles/lift, simulación de campaña y equidad por grupo. |
| `src/predict.py` | Carga el modelo final y devuelve probabilidad, alerta y segmento para clientes nuevos. |
| `src/run_all.py` | Ejecuta todo en orden. |

**Demostración rápida:** `python -m src.predict --demo` muestra un cliente de riesgo alto, uno medio y uno bajo.
