# Defensa técnica individual · Telco Customer Churn

La exposición del equipo dura diez minutos. Cada integrante debe poder explicar las decisiones de los demás y responder preguntas cruzadas. El [informe de EP3](INFORME_EP3.md) contiene los resultados y la evidencia de respaldo.

## Guion de diez minutos

| Tiempo | Diapositiva | Qué defender |
|---|---|---|
| 0:00–0:35 | Caso A | Presentar al equipo. La decisión es a qué clientes contactar con una oferta de retención. |
| 0:35–1:35 | Problema de retención | Explicar el 26,54 % de abandono y por qué las falsas alertas tienen un costo. Citar las metas de recall y precisión. |
| 1:35–2:50 | Calidad, patrones y preparación | Explicar los 11 cargos vacíos, la división estratificada y los patrones por contrato y antigüedad. Vincularlo a CRISP-DM. |
| 2:50–4:30 | Ajuste y ensambles | Mostrar la comparación base/ajustado, los cambios en AP y el contraste contra el árbol individual. |
| 4:30–6:00 | Generalización | Explicar validación anidada, resultados en prueba y la limitación de reutilizar la partición histórica. |
| 6:00–6:55 | K-Means | Justificar k = 3, el valor comercial del segmento C y la separación moderada. |
| 6:55–8:30 | Modelo elegido | Justificar el criterio de selección, mencionar los KPIs y explicar los costos y supuestos de la campaña. |
| 8:30–10:00 | Sesgos y piloto | Comparar las tasas de falsos positivos y proponer un piloto con control. |

## Preguntas cruzadas

**¿Qué aporta la validación cruzada anidada?** El ciclo interno compara hiperparámetros. El fold externo evalúa el pipeline elegido en clientes que el ciclo interno nunca vio. Ambas versiones se comparan con las mismas particiones externas. El test histórico permite verificar la transferencia a una muestra separada, con la limitación de que ya se reportó en EP2.

**¿Por qué optimizar average precision?** El churn es minoritario. AP resume la curva de precisión y recall a lo largo del ranking. La meta comercial después exige un punto de operación. El umbral maximiza precisión con recall de al menos 70 % en las predicciones externas de entrenamiento.

**¿Cómo demostraron el aporte de los ensambles?** Comparar primero cada configuración base con su versión ajustada. Luego comparar Random Forest y boosting contra el árbol ajustado. Random Forest promedia árboles entrenados con remuestreo. Boosting ajusta árboles de forma secuencial para reducir el error. Si alguna diferencia es pequeña, describir magnitud y dispersión sin atribuirle significación estadística.

**¿Cómo eligieron la solución?** Se favorecieron candidatos cuyo umbral logra la precisión mínima en entrenamiento y se ordenaron por AP media externa. Las métricas de test y la simulación muestran las consecuencias de esa decisión. Explicar cuántos contactos, falsas alertas y abandonos omitidos resultaron.

**¿Qué significa el 80 % de la pauta?** Es un nivel de logro por indicador. IE9 e IE11 pesan 20 % cada uno e IE10 e IE12 pesan 30 % cada uno. El ROC-AUC, la exactitud y el recall son métricas del modelo y se interpretan según el objetivo comercial.

**¿Cómo evitaron fuga de información?** Se excluyeron la etiqueta y el ID de los predictores. Se ajustó el preprocesamiento dentro de cada fold. Los hiperparámetros y el umbral se eligieron usando el entrenamiento. El test se reservó para evaluar las configuraciones fijadas.

**¿Para qué sirve K-Means?** Identifica perfiles para diseñar acciones de retención. La tasa de abandono se calcula después del agrupamiento. El segmento C es prioritario para investigar, y la separación moderada justifica acompañar el perfil con el puntaje supervisado y una revisión comercial.

**¿Cómo se verifica la utilidad comercial?** Bajo supuestos explícitos se comparan campañas. En un piloto se asigna la oferta al azar entre clientes elegibles y se mide la diferencia de abandono frente al control, el costo incremental y las tasas por grupo.

**¿Cuál es el principal riesgo de equidad?** Comparar la tasa de falsos positivos entre adultos mayores y el resto, sobre clientes que permanecieron. Revisar alertas antes de actuar y auditar la campaña por edad y género. La etiqueta y los datos disponibles no identifican la causa de la diferencia.

**¿Cómo se reproduce?** Ejecutar todas las celdas del notebook EP3 o correr `python -m src.ep3`. El CSV de prueba, los folds externos, la rejilla y la ficha de selección quedan en `reports/tablas/ep3/`.
