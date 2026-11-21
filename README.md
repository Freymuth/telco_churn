# Predicción y segmentación del abandono de clientes (Telco)

**Asignatura** MLY1101 Machine Learning · **Evaluación Parcial 3** · **Caso A** Telco Customer Churn

**Metodología** CRISP-DM

- [Informe técnico y resumen ejecutivo de EP3](INFORME_EP3.md)
- [Notebook integral de EP3](notebooks/EP3_Telco_Churn.ipynb)
- [Guion de diez minutos y preguntas cruzadas](DEFENSA_EP3.md)

El informe EP3 documenta la comparación de modelos, validación anidada, selección, campaña, equidad y evidencia por indicador de la pauta. Para reproducir la entrega, ejecutar todas las celdas del notebook o usar `python -m src.ep3` después de instalar las dependencias. Las secciones siguientes documentan el punto de partida de la Evaluación 2.

## Problema de negocio

Una empresa de telecomunicaciones pierde clientes cada periodo (26,5 % de abandono en los datos). Contactar a todos con una oferta de retención es caro y regala descuentos a quienes no se iban a ir. La pregunta es **¿qué clientes tienen mayor riesgo, qué los distingue y a quiénes conviene contactar?**

## Objetivos

1. Evaluar la calidad de los datos y prepararlos sin fuga de información.
2. Identificar con EDA los patrones asociados al abandono.
3. Construir, optimizar y comparar **dos modelos supervisados** de clasificación (regresión logística y Random Forest).
4. Segmentar a los clientes con **una técnica no supervisada** (K-Means).
5. Interpretar las métricas y traducirlas en recomendaciones de negocio.
6. Evaluar aspectos éticos y de equidad, y entregar una solución reproducible.

## KPIs históricos de la Evaluación 2

| KPI | Meta | Resultado (test) |
|---|---|---|
| Cobertura de abandonos (recall) | ≥ 70 % | **71,7 %** |
| Precisión de la lista de riesgo | ≥ 53 % (2 × tasa base) | **57,4 %** |
| Lift del 10 % de mayor riesgo | ≥ 2,5 | **2,86** |
| ROC-AUC | ≥ 0,80 | **0,844** |
| Beneficio simulado vs contactar a todos | Mayor | **USD 45.096 vs 25.912** (supuestos ilustrativos) |
| Reducción real del abandono vs grupo de control | — | **Por medir** en un piloto |

## Fuente de datos

`data/raw/Telco_Customer_Churn_Dataset.csv`: 7.043 clientes × 21 columnas (conjunto público Telco Customer Churn de IBM, entregado por la asignatura). Diccionario en `reports/diccionario_datos.md`.

## Resultados históricos de la Evaluación 2

- **Random Forest** (ajustado con `GridSearchCV`): ROC-AUC 0,844; con umbral 0,569 detecta **71,7 %** de los abandonos con precisión **57,4 %**. La regresión logística queda muy cerca (ROC-AUC 0,842).
- **K-Means (k = 3)** separa 3 segmentos estables con abandono de **7 %, 16 % y 44 %**; el de mayor riesgo son clientes nuevos con contrato mensual.
- Contactar al **20 %** de mayor riesgo alcanza el **50 %** de los abandonos.
- Revisión de equidad: el modelo marca más falsos positivos entre **adultos mayores**; se recomienda priorización con revisión humana.

## Estructura del proyecto

```
proyecto_telco_churn/
├── config/config.yaml          Rutas, semilla, rejillas de hiperparámetros, supuestos de negocio
├── data/
│   ├── raw/                    Dataset original (no se modifica)
│   ├── interim/                Datos limpios
│   └── processed/              train.csv y test.csv
├── notebooks/                  01 calidad · 02 EDA · 03 preparación · 04 supervisado · 05 K-Means · 06 negocio
├── src/
│   ├── data_prep.py            Limpieza, validación, preprocesador, división
│   ├── eda.py                  Tablas y gráficos del EDA
│   ├── train.py                Regresión logística + Random Forest (GridSearchCV, umbral, curvas)
│   ├── segmentation.py         K-Means, PCA, comparación con Ward, estabilidad
│   ├── business.py             Lift, simulación de campaña, equidad por grupo
│   ├── predict.py              Predicción para clientes nuevos (CLI)
│   └── run_all.py              Ejecuta todo el pipeline
├── models/                     Modelos entrenados (.joblib) y metadata.json
├── images/                     Gráficos (01–18)
├── reports/                    informe_tecnico.md, etica_privacidad.md, diccionario_datos.md, tablas/
├── requirements.txt
└── README.md
```

## Cómo ejecutarlo

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt

python -m src.ep3                 # reproduce la Evaluación 3
jupyter notebook                  # abrir notebooks/EP3_Telco_Churn.ipynb
python -m src.run_all             # reproduce la Evaluación 2
python -m src.predict --demo      # demostración histórica con el Random Forest de EP2
```

Predicción con datos propios:
```bash
python -m src.predict --csv clientes.csv --salida resultado.csv     # mismas columnas que data/raw
python -m src.predict --json '{"tenure": 2, "Contract": "Month-to-month", ...}'
```

Los notebooks usan las funciones de `src/` y muestran tablas, gráficos e interpretación; los resultados dependen de la semilla (42) y de las versiones de `requirements.txt`.

## Uso responsable

La salida es una **priorización para revisión comercial**, no una decisión automática. No debe usarse para negar servicios, cambiar precios o presionar al cliente. Detalle en `reports/etica_privacidad.md`.
