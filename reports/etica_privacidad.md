# Ética, sesgos y privacidad

**Integrantes:** Fernando Carter · _(agregar a los demás integrantes del grupo)_

## Propósito permitido

La predicción sirve para **priorizar clientes para una revisión de retención**. No debe utilizarse para cancelar servicios, negar descuentos, modificar precios individualmente ni limitar la atención.

## Riesgos identificados y controles

| Riesgo | Posible efecto | Control |
|---|---|---|
| Confundir riesgo con certeza | Contacto injustificado | Mostrar la probabilidad (no solo la etiqueta) y explicar el margen de error; el modelo se equivoca en ≈ 43 % de las alertas (precisión 57 %). |
| Uso del identificador | Memorización o exposición | `customerID` **no** se usa como predictor y el archivo original debe protegerse. |
| Diferencias por edad | Trato desigual | Se midió desempeño por grupo (ver abajo): hay más falsos positivos en adultos mayores. Revisar umbrales por grupo antes de desplegar. |
| Datos desactualizados | Análisis incorrecto | Definir fecha de vigencia y reentrenar con datos recientes. |
| Uso para otro propósito | Pérdida de confianza | Limitar el uso a retención y registrar accesos. |
| Contacto excesivo | Molestia o presión comercial | Frecuencia máxima de contacto y canal de salida. |
| Interpretación causal | Acciones mal justificadas | Presentar los resultados como asociaciones y probar con pruebas A/B. |
| Grupos pequeños | Conclusiones poco confiables | Informar el tamaño de cada grupo (222 adultos mayores en test). |
| Decisión automática | Daño a una persona | Una persona revisa siempre la alerta antes de actuar. |

## Revisión de representación (dataset completo)

| Grupo | Clientes | Tasa de abandono |
|---|---:|---:|
| Mujeres | 3.488 | 26,92 % |
| Hombres | 3.555 | 26,16 % |
| No adulto mayor | 5.901 | 23,61 % |
| Adulto mayor | 1.142 (16,2 %) | 41,68 % |

Las diferencias son descriptivas y pueden deberse a contrato, servicio, precio u otras características; no prueban causalidad.

## Desempeño del modelo por grupo (conjunto de prueba, Random Forest, umbral 0,569)

Fuente: `reports/tablas/negocio/equidad_por_grupo.csv`

| Grupo | Clientes | Abandono real | Con alerta | Recall | Precisión | Falsos positivos |
|---|---:|---:|---:|---:|---:|---:|
| Mujeres | 687 | 28,1 % | 33,6 % | 0,710 | 0,593 | 19,0 % |
| Hombres | 722 | 25,1 % | 32,7 % | 0,724 | 0,555 | 19,4 % |
| No adulto mayor | 1.187 | 23,3 % | 28,3 % | 0,681 | 0,560 | 16,2 % |
| **Adulto mayor** | 222 | 44,1 % | **59,0 %** | 0,816 | 0,611 | **41,1 %** |

**Lectura**
- **Género:** desempeño casi idéntico; no se observa un sesgo relevante.
- **Adultos mayores:** el modelo los marca con mucha más frecuencia y comete más falsos positivos. Parte se explica porque su abandono real es mayor, pero implica que **más adultos mayores que se iban a quedar** recibirían una campaña. Con 222 casos, la estimación es incierta.
- **Mitigaciones posibles:** evaluar umbrales por grupo, probar el modelo sin `SeniorCitizen` y revisar el impacto, y no aplicar decisiones automáticas con efecto económico.

## Principios de privacidad

- **Minimización:** usar solo las variables necesarias; no agregar datos sensibles sin una nueva evaluación.
- **Propósito definido:** comprender el abandono y apoyar la retención; otro uso requiere revisión y comunicación clara.
- **Control de acceso:** solo personal autorizado accede al archivo identificable y a los datos preparados, con registro de accesos.
- **Retención limitada:** datos y predicciones no se conservan indefinidamente.
- **Transparencia y corrección:** la organización debe poder explicar qué información usa y permitir corregir datos erróneos.

## Uso responsable

Usos aceptables: priorizar una revisión comercial; medir patrones agregados; diseñar acciones generales de mejora.

Usos no recomendados: negar beneficios por una predicción; aumentar precios a clientes considerados cautivos; presionar a una persona para evitar su cancelación; compartir datos identificables sin necesidad; asumir que edad o género causan abandono.

## Conclusión

El modelo puede apoyar una estrategia de retención con límites claros: uso como priorización, supervisión humana, revisión de equidad por grupo (en especial adultos mayores) y un piloto con grupo de control antes de escalar.
