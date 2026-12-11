# Model Card — Detección de fraude con tarjeta de crédito

Bloque 6 del Trabajo U3 de Machine Learning II. Responsable: Paulina Godoy. Reúne los resultados de los
bloques 1 (reproducción), 2 (errores por segmentos) y 5 (ética y privacidad), siguiendo la estructura de
Mitchell et al. (2019).

## Detalles del modelo

Clasificador binario que estima la probabilidad de que una transacción con tarjeta de crédito sea fraude y
la marca como fraude si esa probabilidad es mayor o igual a 0,038091. Es el modelo final de la Unidad 2,
reconstruido sin cambios en la Unidad 3.

| Campo | Valor |
| --- | --- |
| Nombre y versión | `xgboost_ponderado_platt`, versión 1.0.0-u2 |
| Autores | Hernán Bustos, Francisco Chávez, Paulina Godoy y Elías Orellana (Machine Learning II, Ingeniería en Inteligencia Artificial) |
| Algoritmo base | XGBoost (gradient boosting de árboles), `XGBClassifier` de xgboost 3.4.1 |
| Hiperparámetros | 300 árboles, profundidad máxima 4 (hasta 16 hojas), learning_rate 0,05, subsample 0,8, colsample_bytree 0,8, reg_lambda 1, min_child_weight 1, tree_method hist, semilla 42 |
| Tratamiento del desbalance | `scale_pos_weight` = 598,95 (transacciones legítimas / fraudes del conjunto de ajuste) |
| Calibración | Platt (sigmoide) sobre la probabilidad del modelo base, ajustada en un conjunto de calibración separado (a = −9,944; b = 8,149) |
| Regla de decisión | Fraude si p ≥ 0,038091, umbral de Bayes = costo FP / (costo FP + costo FN) |
| Costos supuestos | FP = 5 unidades monetarias (revisión manual); FN = 126,26 (monto medio de los fraudes del conjunto de ajuste) |
| Entradas | 30 variables numéricas: Time, V1 a V28 (componentes PCA) y Amount |
| Salida | Probabilidad calibrada de fraude y decisión binaria |
| Selección | Mayor AP media en validación cruzada de 3 folds (0,8438) entre 11 candidatos: Random Forest, XGBoost, LightGBM y SVM con distintos tratamientos del desbalance |
| Entorno | Python 3.13, scikit-learn 1.9.1, xgboost 3.4.1; entrenado en Linux (ver limitaciones) |

## Uso previsto

Priorizar transacciones para revisión manual por un equipo antifraude, como candidato para un piloto. El
modelo no bloquea transacciones por sí solo: marca las sospechosas y una persona decide.

- Usuarios previstos: analistas de prevención de fraude del emisor de la tarjeta.
- Entrada: una transacción con las mismas 30 variables y la misma transformación PCA del dataset de origen.
- Operación: puntuación en tiempo real de cada transacción o por lotes, según el escenario (bloque 7).
- Condición de uso: que los costos reales de un falso positivo y un falso negativo sean cercanos a los
  supuestos; si cambian, el umbral de Bayes debe recalcularse.

## Uso fuera de alcance

- Decisiones automáticas sin revisión humana, como bloquear la tarjeta o rechazar la compra sin intervención.
- Evaluar o perfilar a personas (riesgo crediticio, límites de crédito, acceso a productos): el modelo
  puntúa transacciones, no clientes.
- Datos de otros emisores, países o períodos sin validar antes: se entrenó con dos días de septiembre de
  2013 de titulares europeos.
- Transacciones que no pasen por la misma transformación PCA: el modelo no acepta variables originales.
- Usar la probabilidad sin calibrar del modelo base para decidir: el umbral solo es válido con la
  probabilidad calibrada.

## Datos de entrenamiento y evaluación

Dataset Credit Card Fraud Detection (ULB, Kaggle): transacciones con tarjeta de crédito de titulares
europeos en dos días de septiembre de 2013. Tras eliminar 1.081 filas duplicadas exactas quedan 283.726
transacciones y 473 fraudes (0,167 %).

- Variables: Time (segundos desde la primera transacción), Amount (monto) y V1 a V28, componentes
  principales (PCA) entregados ya transformados por el proveedor para proteger la confidencialidad; las
  variables originales no están disponibles.
- Partición estratificada por la clase, con índices fijos guardados en `artefactos/indices_particion.npz`;
  ningún conjunto comparte filas con otro.

| Conjunto | Uso | Transacciones | Fraudes |
| --- | --- | --- | --- |
| Ajuste | Entrenar el modelo base y elegirlo por validación cruzada | 136.188 | 227 |
| Calibración | Ajustar Platt | 45.396 | 76 |
| Decisión | Elegir el método de calibración y revisar el umbral | 45.396 | 75 |
| Test reservado | Evaluación final, usado una sola vez | 56.746 | 95 |

Verificación del archivo: SHA-256 `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`.

## Métricas de desempeño

En el test reservado, el modelo calibrado detecta 75 de 95 fraudes (recall 0,789) con 25 falsas alarmas
entre 56.651 transacciones legítimas, y obtiene AP 0,818. Por el fuerte desbalance (0,167 % de fraude), la
métrica principal es la AP (área bajo la curva precisión-recall) y no la exactitud: marcar todo como
legítimo daría 99,83 % de exactitud con recall cero.

| Métrica | Decisión | Test reservado |
| --- | --- | --- |
| AP (precisión promedio) | 0,8210 | 0,8179 |
| ROC-AUC | 0,9751 | 0,9754 |
| Brier sin calibrar | 0,000629 | 0,000644 |
| Brier calibrado (Platt) | 0,000440 | 0,000494 |

Operación según el umbral, con FN = 126,26 y FP = 5 unidades monetarias:

| Conjunto | Umbral | TN | FP | FN | TP | Precisión | Recall | Costo |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Decisión | 0,5 | 45.311 | 10 | 12 | 63 | 0,863 | 0,840 | 1.565,18 |
| Decisión | 0,038 (Bayes, elegido) | 45.302 | 19 | 12 | 63 | 0,768 | 0,840 | 1.610,18 |
| Test | 0,5 | 56.643 | 8 | 21 | 74 | 0,902 | 0,779 | 2.691,56 |
| Test | 0,038 (Bayes, elegido) | 56.626 | 25 | 20 | 75 | 0,750 | 0,789 | 2.650,30 |

En test, el umbral de Bayes detecta un fraude más que el umbral 0,5 a cambio de 17 falsas alarmas
adicionales, y reduce el costo total en 1,5 %. Estas cifras se reprodujeron exactamente desde la U2
(bloque 1).

## Desempeño por segmentos

El recall no es homogéneo: con el umbral de Bayes, en el test reservado va de 0,58 en montos de 1 a 10
hasta 1,00 en montos de 10 a 100, y de 0,63 entre las 12 y las 17 h hasta 1,00 entre las 6 y las 11 h.
Cada segmento tiene entre 12 y 35 fraudes, así que los intervalos de confianza (Wilson, 95 %) son anchos.

| Tramo de monto | Transacciones | Fraudes | Tasa de fraude (%) | Recall | IC 95 % del recall | FNR | FP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ≤ 1 | 6.202 | 35 | 0,56 | 0,77 | 0,61 – 0,88 | 0,23 | 7 |
| 1 a 10 | 13.974 | 12 | 0,09 | 0,58 | 0,32 – 0,81 | 0,42 | 2 |
| 10 a 100 | 25.367 | 22 | 0,09 | 1,00 | 0,85 – 1,00 | 0,00 | 8 |
| 100 a 500 | 9.370 | 14 | 0,15 | 0,79 | 0,52 – 0,92 | 0,21 | 3 |
| > 500 | 1.833 | 12 | 0,65 | 0,67 | 0,39 – 0,86 | 0,33 | 5 |
| Total | 56.746 | 95 | 0,17 | 0,79 | 0,70 – 0,86 | 0,21 | 25 |

| Franja horaria | Transacciones | Fraudes | Tasa de fraude (%) | Recall | IC 95 % del recall | FNR | FP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 00 a 05 h | 4.892 | 27 | 0,55 | 0,89 | 0,72 – 0,96 | 0,11 | 5 |
| 06 a 11 h | 14.063 | 19 | 0,14 | 1,00 | 0,83 – 1,00 | 0,00 | 7 |
| 12 a 17 h | 19.284 | 30 | 0,16 | 0,63 | 0,46 – 0,78 | 0,37 | 6 |
| 18 a 23 h | 18.507 | 19 | 0,10 | 0,68 | 0,46 – 0,85 | 0,32 | 7 |

La hora se deriva de Time suponiendo que el segundo 0 es la medianoche; el dataset no lo documenta.

- Estabilidad: la diferencia por franja horaria es significativa en test (prueba de permutación,
  p = 0,004) pero no en el conjunto de decisión (p = 0,85), donde el recall de 12 a 17 h es 0,83. La
  diferencia por monto es más débil en test (p = 0,039) y en decisión (p = 0,09).
- Brecha consistente: el tramo de 1 a 10 tiene recall cercano a 0,60 tanto en decisión (0,62) como en
  test (0,58).
- Los fraudes no detectados no dependen del umbral: casi todos quedan en la probabilidad mínima que puede
  dar el modelo calibrado (0,0003), es decir, el modelo los ve como transacciones normales.

Fuente: bloque 2, `notebooks/02_errores_segmentos.ipynb` y `resultados/bloque2_segmentos_*.csv`.

## Consideraciones éticas y privacidad

El modelo no usa atributos protegidos (sexo, edad, nacionalidad), pero eso no garantiza equidad: los
errores pueden concentrarse en ciertos montos u horarios y, a través de ellos, en ciertos grupos de
clientes.

- Equidad entre segmentos: la mayor parte de la asimetría es riesgo real. La tasa de fraude varía casi
  9 veces entre tramos de monto y hasta 6 veces entre franjas horarias, lo que explica las diferencias de
  precisión y de falsas alarmas.
- Brecha evitable del modelo: el tramo de 1 a 10 tiene recall cercano a 0,60 de forma consistente, con
  buena calibración y pocos ejemplos de entrenamiento (33 fraudes). Los titulares de compras pequeñas
  reciben menos protección sin una razón de riesgo que lo justifique.
- El umbral y los costos no son la causa: la calibración es correcta por segmento y valorar cada fraude
  por su monto no recupera ningún fraude grande, pero deja de detectar 28 fraudes pequeños en decisión y
  test.
- Sin auditoría demográfica: el dataset no tiene atributos de los titulares, por lo que no se puede
  comprobar si algún segmento se asocia con características protegidas.
- Impacto de los errores: un falso negativo traslada la pérdida al titular o al emisor; un falso positivo
  puede bloquear temporalmente una compra legítima, y las falsas alarmas se concentran en compras muy
  pequeñas y muy grandes. La revisión humana obligatoria mitiga el segundo.
- Privacidad: PCA no es anonimización sino, a lo sumo, seudonimización, porque es una transformación
  lineal reversible para quien tenga las cargas. Time y Amount vienen en claro y el 96,9 % de las
  transacciones es única por ese par.
- Responsabilidades del equipo: minimización (registrar solo lo indispensable en la operación y evaluar si
  Time es necesaria), control de acceso a datos, artefactos y registro de modelos, y no intentar
  reidentificar a titulares.

Fuente: bloque 5, `notebooks/05_etica_privacidad.ipynb`. El calificativo del equipo es que el problema de
equidad es moderado.

## Advertencias y limitaciones

- Ventana temporal corta: dos días de 2013. La partición aleatoria no evalúa el desempeño en períodos
  futuros, y los patrones de fraude cambian; hace falta validación temporal y monitoreo de deriva
  (bloque 8).
- Pocos fraudes: con 95 fraudes en test, cada fraude detectado o perdido mueve el recall en 1,05 puntos.
  Las métricas tienen incertidumbre amplia y los segmentos pequeños, todavía más.
- Costos supuestos: FP = 5 y FN = monto medio de los fraudes de ajuste son supuestos del equipo. El umbral
  cambia con ellos: para una razón FN/FP de 10 sería 0,091 y para 100, 0,0099.
- Costo FN constante: todo fraude no detectado se valora en 126,26. Con el monto real de cada fraude, en
  test el umbral 0,5 cuesta menos que el de Bayes (3.832,56 frente a 3.913,80), porque el único fraude
  adicional que detecta el umbral de Bayes es de 3,76.
- Fraudes fuera del alcance del umbral: 20 fraudes de test no se detectan y casi todos quedan en la
  probabilidad mínima del modelo calibrado, así que bajar el umbral no los recupera.
- Techo de la calibración: la probabilidad calibrada no supera 0,857, de modo que no distingue entre
  fraudes de alta confianza.
- Interpretabilidad limitada: V1 a V28 son componentes PCA sin significado de negocio, así que las
  explicaciones (bloques 3 y 4) solo pueden señalar componentes, no causas concretas.
- Calibración: Platt se ajustó con 76 fraudes. Si cambia la prevalencia del fraude, las probabilidades
  dejan de estar calibradas y el umbral de Bayes deja de ser óptimo.
- Reproducibilidad: el modelo solo se reentrena idéntico en Linux; en Windows o macOS, XGBoost produce
  árboles distintos con las mismas versiones y semilla. Los artefactos guardados sí dan las mismas
  predicciones en cualquier sistema.
- Sin reentrenar con todo el desarrollo: los conjuntos de calibración y decisión no se usaron para
  entrenar, y reentrenar con ellos exigiría volver a validar el umbral.
