# Informe técnico: predicción y segmentación del abandono de clientes (Telco)

**Asignatura:** MLY1101 Machine Learning · **Evaluación Parcial N°2** · **Caso A:** Predicción de abandono de clientes (Telco Customer Churn)
**Integrantes:** Fernando Carter · _(agregar a los demás integrantes del grupo)_
**Metodología:** CRISP-DM · **Lenguaje:** Python 3 (pandas, scikit-learn)

> Este informe resume el proyecto y apunta a los notebooks y al código donde se puede reproducir cada resultado.
> Todos los números provienen de `reports/tablas/` y de la ejecución de los notebooks `notebooks/01` a `06`.

---

## 1. Resumen ejecutivo

- Se analizaron **7.043 clientes** de una empresa de telecomunicaciones; **26,54 %** abandonó el servicio.
- Se construyeron **dos modelos supervisados** (regresión logística y Random Forest) y **una técnica no supervisada** (K-Means).
- El mejor modelo (Random Forest) logra **ROC-AUC 0,844** en el conjunto de prueba y, con un umbral elegido por validación cruzada, **detecta 71,7 % de los abandonos con una precisión de 57,4 %** (2,2 veces mejor que elegir al azar).
- La segmentación identifica **3 grupos de clientes** con tasas de abandono de **7 %, 16 % y 44 %**. El grupo de mayor riesgo (clientes nuevos con contrato mensual) agrupa al 44,5 % de los clientes.
- Contactar solo al 20 % de clientes de mayor riesgo alcanza **50 %** de los abandonos; con supuestos ilustrativos, una campaña focalizada con el modelo genera un beneficio simulado ≈ **1,7 veces** el de contactar a todos.
- Las recomendaciones principales son: reforzar los primeros 6 meses, incentivar contratos anuales, revisar la experiencia de fibra óptica y ofrecer soporte técnico de prueba a los clientes de riesgo. Estas acciones deben validarse con pruebas A/B.

## 2. Descripción del problema de negocio

Una empresa de telecomunicaciones pierde clientes cada periodo. Retener a un cliente suele costar menos que captar uno nuevo, pero un programa de retención que contacta a **todos** gasta recursos en clientes que no se iban a ir y puede regalar descuentos innecesarios.

**Pregunta de negocio:** ¿qué clientes tienen mayor riesgo de abandonar, qué los distingue y a quiénes conviene contactar con una oferta de retención?

**Problema de ML:** clasificación binaria (abandona = 1, permanece = 0) con clases desbalanceadas, más segmentación no supervisada para diseñar acciones diferenciadas.

## 3. Objetivos del proyecto

**Objetivo general:** desarrollar y evaluar una solución de Machine Learning que identifique clientes con alto riesgo de abandono y los segmente en grupos accionables, para apoyar una estrategia de retención focalizada.

**Objetivos específicos**
1. Evaluar la calidad de los datos y corregir sus problemas sin perder clientes válidos.
2. Identificar mediante EDA los patrones y variables asociados al abandono.
3. Preparar los datos para modelar evitando fuga de información (división previa y `Pipeline`).
4. **Construir, optimizar y comparar al menos dos modelos supervisados de clasificación** y elegir el umbral de decisión según una meta de negocio.
5. **Segmentar a los clientes con una técnica no supervisada**, justificar el número de grupos y validar su estabilidad.
6. Interpretar las métricas y **traducirlas en recomendaciones y en una simulación de impacto**.
7. Evaluar riesgos éticos (privacidad, uso responsable, equidad por grupo).
8. Entregar una solución **reproducible** y un script para predecir clientes nuevos.

## 4. Definición de KPIs

| Tipo | KPI | Meta | Resultado | Estado |
|---|---|---|---|---|
| Negocio | **Cobertura de abandonos** (recall) | ≥ 70 % | **71,7 %** (RF, test) | Cumplido |
| Negocio | **Precisión de la lista de riesgo** | ≥ 2 × la tasa base (≥ 53 %) | **57,4 %** (2,2 ×) | Cumplido |
| Negocio | **Lift del 10 % de mayor riesgo** | ≥ 2,5 | **2,86** (75,9 % de abandono en ese decil) | Cumplido |
| Negocio | **Beneficio neto simulado** frente a contactar a todos | Mayor | **USD 45.096 vs 25.912** (supuestos ilustrativos) | Cumplido en simulación |
| Modelo | **ROC-AUC** | ≥ 0,80 | **0,844** | Cumplido |
| Modelo | **Average precision** | > tasa base (0,265) | **0,650** | Cumplido |
| Operación | **Reducción real de la tasa de abandono** de clientes contactados vs grupo de control | Por definir | — | **Por medir** en una campaña piloto |

> El único KPI que realmente resuelve el problema de negocio es la **reducción del abandono**, y solo puede medirse con una campaña piloto. Los demás miden qué tan bien el modelo permite focalizarla.

## 5. Fuentes de datos

| Dato | Detalle |
|---|---|
| Archivo | `data/raw/Telco_Customer_Churn_Dataset.csv` |
| Contenido | 7.043 clientes × 21 columnas (antigüedad, servicios, contrato, facturación, forma de pago, perfil y `Churn`) |
| Origen | Conjunto público conocido como **Telco Customer Churn de IBM** (entregado por la asignatura) |
| SHA-256 | `88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a` |
| Diccionario | `reports/diccionario_datos.md` |

El archivo no trae fecha de extracción ni licencia. Antes de reutilizarlo fuera del curso se debe confirmar su procedencia y licencia. **No tiene variable temporal**, lo que limita la validación fuera de periodo.

## 6. Metodología: CRISP-DM

| Fase | Qué se hizo | Dónde |
|---|---|---|
| 1. Comprensión del negocio | Problema, objetivos y KPIs (secciones 2–4) | Este informe |
| 2. Comprensión de los datos | Calidad, tipos, desbalance, EDA | `notebooks/01`, `02` · `src/eda.py` |
| 3. Preparación de los datos | Limpieza, división 80/20 estratificada, escalado y One-Hot en `Pipeline` | `notebooks/03` · `src/data_prep.py` |
| 4. Modelado | Regresión logística, Random Forest (con `GridSearchCV`), K-Means | `notebooks/04`, `05` · `src/train.py`, `src/segmentation.py` |
| 5. Evaluación | Métricas, umbral, curvas, importancias, simulación de negocio, equidad | `notebooks/04`, `06` · `src/business.py` |
| 6. Despliegue | **No se despliega.** Se entrega `src/predict.py` para priorizar clientes y recomendaciones para un piloto | `src/predict.py` |

CRISP-DM es iterativo: el EDA (por ejemplo, el desbalance y la multicolinealidad) condicionó la elección de métricas y la interpretación de coeficientes.

## 7. Calidad de datos y análisis exploratorio (EDA)

**Calidad:** sin filas duplicadas ni `customerID` repetidos. `TotalCharges` venía como texto por 11 espacios en blanco; esos clientes tienen `tenure = 0` (recién incorporados), por lo que se imputaron con 0 y **se conservaron los 7.043 clientes**.

**Desbalance:** 5.174 permanecen y 1.869 abandonan (26,54 %). Un modelo que siempre predice «permanece» tendría ≈ 73,5 % de accuracy y recall 0: el accuracy no sirve como métrica principal.

**Patrones principales** (asociaciones, no causas)

| Variable | Hallazgo |
|---|---|
| Contrato | Mensual **42,7 %** de abandono; 1 año 11,3 %; 2 años 2,8 %. |
| Antigüedad | Primeros 6 meses: **52,9 %**; más de 48 meses: 9,5 %. Mediana: 10 meses (abandona) vs 38 (permanece). |
| Internet | Fibra óptica **41,9 %**; DSL 19,0 %; sin internet 7,4 %. |
| Servicios de apoyo | Sin soporte técnico 41,6 % vs 15,2 % con soporte; sin seguridad en línea 41,8 % vs 14,6 %. |
| Pago | Cheque electrónico **45,3 %**; otros medios 15–19 %. |
| Cargo mensual | Promedio 74,4 (abandona) vs 61,3 (permanece). |
| Perfil | Adultos mayores 41,7 % vs 23,6 %; sin pareja 33,0 % vs 19,7 %; facturación electrónica 33,6 % vs 16,3 %. |
| Correlación | `tenure` y `TotalCharges`: **0,83** (multicolinealidad). |

Gráficos: `images/01` a `09`.

## 8. Preparación y transformación de datos

1. División **estratificada 80/20** (semilla 42): 5.634 clientes en train y 1.409 en test, ambos con 26,5 % de abandono. Se hace **antes** de ajustar cualquier transformación.
2. `StandardScaler` para `tenure`, `MonthlyCharges` y `TotalCharges`; `OneHotEncoder(handle_unknown="ignore")` para 16 variables categóricas (46 variables resultantes).
3. Todo dentro de un `Pipeline` de scikit-learn: el preprocesamiento se ajusta solo con train (y con cada fold en CV). Se comprueba en `notebooks/03`.
4. Se excluye `customerID` de los predictores.

## 9. Modelos supervisados

| Aspecto | Decisión y justificación |
|---|---|
| **Regresión logística** | Línea base interpretable (coeficientes). `class_weight="balanced"`. Rejilla: `C ∈ {0,01; 0,1; 1; 10}` → mejor `C = 1`. |
| **Random Forest** | Captura no linealidades e interacciones; no exige escalado. `class_weight="balanced_subsample"`. Rejilla: `max_depth ∈ {6, 10, None}`, `min_samples_leaf ∈ {3, 5, 10, 20}`, 300 árboles → mejor `max_depth = None`, `min_samples_leaf = 20`. |
| **Búsqueda** | `GridSearchCV`, 5 folds estratificados, **solo sobre train**, métrica *average precision* (apropiada para la clase minoritaria). |
| **Umbral** | Se maximiza la precisión sujeto a **recall ≥ 70 %**, usando predicciones fuera de fold en train (no se usa test). |
| **Modelo final** | Elegido por average precision fuera de fold (RF 0,658 vs RL 0,657: **casi empate**). |

Los hiperparámetros se seleccionaron con todo el conjunto de entrenamiento antes de calcular las predicciones fuera de fold. Estas predicciones sirven para seleccionar el umbral, pero sus métricas pueden ser optimistas. Una validación cruzada anidada permitiría estimar también el efecto de la búsqueda de hiperparámetros sin usar el conjunto de prueba para decidir.

**Resultados en test (evaluación única)**

| Modelo | Umbral | Accuracy | Precisión | Recall | F1 | ROC-AUC | Avg. precision |
|---|---|---|---|---|---|---|---|
| Regresión logística | 0,50 | 0,738 | 0,504 | 0,783 | 0,614 | 0,842 | 0,633 |
| Regresión logística | **0,612** (CV) | 0,766 | 0,546 | 0,701 | 0,614 | 0,842 | 0,633 |
| Random Forest | 0,50 | 0,754 | 0,525 | 0,789 | 0,630 | 0,844 | 0,650 |
| Random Forest | **0,569** (CV) | **0,784** | **0,574** | **0,717** | **0,637** | **0,844** | **0,650** |

**Matriz de confusión (umbral CV):** RL: 817 VN, 218 FP, 112 FN, 262 VP · RF: 836 VN, 199 FP, 106 FN, 268 VP.

**Interpretación**
- Ambos modelos ordenan bien el riesgo (ROC-AUC ≈ 0,84). La diferencia entre ellos es **pequeña**; RF es levemente mejor en todas las métricas, la regresión logística es más explicable.
- El accuracy (0,78) apenas supera al 0,735 de «predecir siempre permanece»; el valor está en recall y precisión.
- Con RF y umbral 0,569, de cada 100 clientes marcados ≈ 57 realmente abandonan, y se detectan 268 de 374 abandonos.
- **Importancia por permutación:** `Contract`, `tenure`, `TotalCharges`, `InternetService`, `OnlineSecurity` y `TechSupport` (RF); `tenure`, `InternetService`, `MonthlyCharges` y `Contract` (RL). Coinciden con el EDA.
- **Coeficientes de la regresión logística** (aprox.): fibra +0,72 (OR ≈ 2,05), contrato mensual +0,66 (≈ 1,94), contrato de 2 años −0,77 (≈ 0,46), antigüedad −1,14 por desviación estándar (≈ 0,32). `MonthlyCharges` sale **negativa** por multicolinealidad con los servicios y la antigüedad: los coeficientes no deben leerse de forma aislada ni como causalidad.

Gráficos: `images/10` a `13`.

## 10. Aprendizaje no supervisado: segmentación con K-Means

K-Means usa solo los predictores transformados (**sin `Churn`**), ajustados con train. Se evaluó k de 2 a 8.

| k | Silhouette | Davies-Bouldin | Inercia |
|---|---|---|---|
| 2 | 0,251 | 1,334 | 51.022 |
| **3** | **0,249** | 1,611 | 40.529 (−21 %) |
| 4 | 0,204 | 1,950 | 37.553 (−7 %) |

**Decisión k = 3.** Silhouette casi igual a k = 2, codo en k = 3 y mayor valor de negocio: con k = 2 solo se separa el grupo «sin internet» (1.214 clientes) del resto; con k = 3 el resto se divide en dos grupos con abandono muy distinto. Davies-Bouldin favorece a k = 2 y el silhouette (≈ 0,25) indica **separación moderada**.

| Segmento | % clientes | Abandono (train / test) | Perfil |
|---|---|---|---|
| **A · Solo telefonía** | 21,5 % | 7,2 % / 8,0 % | Sin internet, cargo bajo (21), antigüedad 30 meses. |
| **B · Veteranos con servicios** | 34,0 % | 15,7 % / 13,3 % | Antigüedad 57 meses, cargo alto (89), 62 % fibra, 57 % con soporte técnico, 54 % con seguridad, 26 % con contrato mensual. |
| **C · Nuevos con contrato mensual** | 44,5 % | **44,2 % / 43,6 %** | Antigüedad 15 meses, 87 % contrato mensual, 52 % fibra, 22 % con soporte, 50 % paga con cheque electrónico. |

**Validación:** las tasas se mantienen en test (generalizan); el clustering jerárquico Ward da silhouette 0,224 y ARI 0,71 respecto de K-Means (acuerdo moderado-alto); la solución es **estable** entre 5 semillas (ARI = 1,0).
**Limitaciones:** distancia euclídea sobre variables mezcladas, grupos supuestos esféricos, PCA 2D explica ≈ 45 % de la varianza (solo visual). Los segmentos son descriptivos.

Gráficos: `images/14` a `16`.

## 11. Interpretación para el negocio

**¿Cuántos abandonos se capturan si se contacta solo a los más riesgosos?** (test, `images/17`)

| Clientes contactados (mayor riesgo) | Abandonos alcanzados | Precisión |
|---|---|---|
| 10 % | 28,6 % | 75,9 % |
| 20 % | 50,3 % | 66,7 % |
| 30 % | 65,8 % | 58,2 % |
| 40 % | 78,9 % | 52,3 % |

Los tres deciles de menor riesgo casi no tienen abandonos (< 6 %): no conviene contactarlos.

**Simulación de campaña** (`images/18`). Supuestos **ilustrativos** (no vienen del dataset): costo de contacto USD 5, tasa de aceptación 30 %, descuento del 20 % para quien acepta, horizonte 12 meses. Si aceptan los que iban a irse se retienen; si aceptan los que no se iban, se pierde el descuento.

| Estrategia | Contactados | Abandonos alcanzados | Falsos positivos | Beneficio neto simulado |
|---|---|---|---|---|
| Sin intervención | 0 | 0 | 0 | 0 |
| Contactar a todos | 1.409 | 374 | 1.035 | USD 25.912 |
| **Modelo (prob. ≥ 0,57)** | **467** | **268** | **199** | **USD 45.096** |
| Top 30 % de riesgo | 423 | 246 | 177 | USD 42.431 |
| Top 20 % de riesgo | 282 | 188 | 94 | USD 34.697 |
| Top 10 % de riesgo | 141 | 107 | 34 | USD 22.169 |

Con tasa de éxito de solo 5 %, contactar a todos **pierde dinero** (≈ −USD 1.550) y la estrategia con el modelo aún gana (≈ USD 5.600). La conclusión robusta es el **orden de las estrategias**, no los dólares exactos.

**Cruce con la segmentación:** reciben alerta el **63 %** del Segmento C, el 10 % del B y el 1 % del A.

**Recomendaciones**

| # | Acción | Evidencia |
|---|---|---|
| 1 | Programa de **bienvenida y seguimiento durante los primeros 6 meses**. | 52,9 % de abandono en 0–6 meses; Segmento C con 15 meses de antigüedad media. |
| 2 | **Incentivar el paso de contrato mensual a anual** a clientes con alerta del Segmento C. | 42,7 % vs 11,3 % vs 2,8 %. |
| 3 | **Revisar la experiencia de fibra óptica** (calidad y precio frente a la competencia). | 41,9 % vs 19,0 % (DSL). |
| 4 | **Soporte técnico / seguridad en línea de prueba** para clientes de riesgo que no los tienen. | 41,6 % vs 15,2 %. Asociación, no causalidad: validar con A/B. |
| 5 | **Promover débito automático o tarjeta** en vez de cheque electrónico. | 45,3 % vs 15–19 %. |
| 6 | **No intervenir** al Segmento A; **monitorear** al B y contactarlo solo con alerta. | 7,2 % y 15,7 % de abandono. |

**Cómo usar el modelo:** ordenar clientes por probabilidad, contactar según la capacidad del equipo (top 20–30 %) o con umbral 0,57 y **dejar la decisión final en una persona**. Antes de escalar, hacer un **piloto con grupo de control** para medir la reducción real del abandono (KPI pendiente).

## 12. Ética, equidad y privacidad (resumen; detalle en `reports/etica_privacidad.md`)

- **Propósito permitido:** priorizar revisión comercial. No usar la predicción para negar servicios, subir precios o presionar al cliente.
- **Privacidad:** minimización (se excluye `customerID`), control de acceso, propósito definido y retención limitada.
- **Equidad (test):** por **género** el desempeño es casi idéntico (recall 0,71 vs 0,72; falsos positivos 19,0 % vs 19,4 %). Para **adultos mayores** el modelo emite alerta con más frecuencia (59 % vs 28 %) y tiene una tasa de falsos positivos mayor (41 % vs 16 %), aunque también abandonan más (44 % vs 23 %). Por eso la alerta debe ser solo una priorización con revisión humana y se recomienda evaluar umbrales por grupo antes de desplegar.

## 13. Limitaciones

- Sin variable temporal: no hay validación fuera de periodo ni análisis de deriva.
- Los resultados económicos dependen de supuestos que no provienen de los datos.
- Las relaciones encontradas son asociaciones; las acciones deben probarse con experimentos.
- Los segmentos tienen separación moderada (silhouette ≈ 0,25).
- Solo hay 222 adultos mayores en test; sus métricas por grupo son menos estables.
- Las probabilidades no fueron calibradas formalmente.

## 14. Reproducibilidad

```bash
python -m venv .venv && .venv\Scripts\activate    # Windows (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
python -m src.run_all                              # ejecuta todo el pipeline (≈ 3 minutos)
python -m src.predict --demo                       # predicción de ejemplo
jupyter notebook                                   # abrir notebooks/01 ... 06 en orden
```
Los resultados dependen de la semilla (42) y de las versiones de las librerías fijadas en `requirements.txt`.

## 15. Conclusiones

1. Los datos son de buena calidad y el abandono se concentra en clientes **nuevos, con contrato mensual, fibra óptica, pago con cheque electrónico y sin servicios de apoyo**.
2. Dos modelos supervisados correctamente evaluados alcanzan ROC-AUC ≈ 0,84; el Random Forest ajustado detecta ≈ 72 % de los abandonos con 57 % de precisión.
3. La segmentación entrega 3 grupos estables y accionables; el de mayor riesgo (44 % de abandono) es el foco de las campañas.
4. Focalizar con el modelo es más conveniente que contactar a todos y protege frente a campañas poco efectivas.
5. Antes de desplegar se necesita un piloto con grupo de control, validación temporal y revisión de equidad (adultos mayores).
