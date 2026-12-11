# Model Card — `xgboost_ponderado_platt` versión 1.0.0-u2

Bloque 6 del Trabajo U3 de Machine Learning II. Estructura de Mitchell et al. (2019). Todas las cifras
salen de `artefactos/metadata.json`, `artefactos/registro_modelo.json` y `resultados/*.csv`; cuando una
cifra se calcula a partir de ellas, se indica cómo. Hay dos excepciones: la selección del modelo, que viene
del notebook de la U2, y el porcentaje de transacciones únicas por (`Time`, `Amount`), que viene de la salida
del bloque 5 en el notebook de entrega. Cada cifra por segmento indica su conjunto: el test reservado o la unión de
los conjuntos de decisión y test, que en los bloques 2 y 5 se llama «evaluación».

## Detalles del modelo

Clasificador binario que estima la probabilidad calibrada de que una transacción con tarjeta de crédito sea
fraude y la marca como fraude si esa probabilidad es mayor o igual al umbral de Bayes. Es el modelo final
de la Unidad 2, reconstruido sin cambios en la Unidad 3.

| Campo | Valor |
| --- | --- |
| Nombre y versión | `xgboost_ponderado_platt`, versión `1.0.0-u2` |
| Etapa en el registro | staging (pendiente de aprobación) |
| Autores | Hernán Bustos, Francisco Chávez, Paulina Godoy y Elías Orellana (Machine Learning II, Ingeniería en Inteligencia Artificial) |
| Fecha de creación de los artefactos | 2026-12-11 (15:37 UTC) |
| Fecha de registro | 2026-12-11 (15:40 UTC) |
| Commit del código | `21efc38` (`21efc38ae99c9a8627c04519dc9b60e650d1508f`) |
| Algoritmo base | XGBoost, `xgboost.sklearn.XGBClassifier` |
| Hiperparámetros | `n_estimators` 300, `max_depth` 4, `max_leaves` 16, `learning_rate` 0,05, `subsample` 0,8, `colsample_bytree` 0,8, `reg_lambda` 1,0, `min_child_weight` 1,0, `grow_policy` depthwise, `tree_method` hist, `objective` binary:logistic, `eval_metric` logloss, `random_state` 42, `n_jobs` 4 |
| Tratamiento del desbalance | `scale_pos_weight` = 598,947 (legítimas / fraudes del conjunto de ajuste) |
| Calibración | Platt (sigmoide), `CalibratedClassifierCV(FrozenEstimator(modelo_base), method='sigmoid', ensemble=False)`, ajustada en el conjunto de calibración: a = −9,943971; b = 8,149441 |
| Regla de decisión | Fraude si p ≥ 0,038091. Umbral de Bayes = costo FP / (costo FP + costo FN) |
| Costos | FP = 5,0; FN = 126,264934 (media de `Amount` de los fraudes del conjunto de ajuste) |
| Entradas | 30 variables numéricas (`float`), en este orden: `Time`, `V1` a `V28` y `Amount` |
| Salida | Probabilidad calibrada de fraude y decisión binaria |
| Selección del modelo | Mejor AP media de validación cruzada entre 11 candidatos de la U2: 0,843847 (desviación entre folds 0,053835), con validación cruzada estratificada de 3 folds sobre el conjunto de ajuste. Fuente: notebook de la U2 |
| Artefactos | `modelo_base.ubj` (SHA-256 `8f9de91583edbf674ca88cd823a03da38135b4c8c887a59c5b9db90545cb48ac`) y `modelo_final.joblib` (SHA-256 `9070599f5a46d63384d5fef1cf4b0c41b84d44595ba90058ab0f7d0bd3435418`); huella del servicio `0be62a4ffd372715` |
| Entorno de creación | Python 3.13.18, `Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39` (WSL 2 con Ubuntu 24.04); numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, scikit-learn 1.9.1, imbalanced-learn 0.14.2, xgboost 3.4.1, lightgbm 4.7.0, matplotlib 3.11.2, joblib 1.6.0, shap 0.54.1 |

## Uso previsto

Priorizar transacciones para que un equipo antifraude las revise manualmente, como candidato para un
piloto. El modelo no bloquea transacciones por sí solo: marca las sospechosas y una persona decide.

- Usuarios previstos: analistas de prevención de fraude del emisor de la tarjeta.
- Entrada: una transacción con las mismas 30 variables y la misma transformación PCA del dataset de origen.
- Operación: puntuación de cada transacción en tiempo real o por lotes (bloque 7).
- Condición de uso: que los costos reales de un falso positivo y de un falso negativo sean cercanos a los
  supuestos. Si cambian, hay que recalcular el umbral de Bayes.

## Uso fuera de alcance

- Decisiones automáticas sin revisión humana, como bloquear la tarjeta o rechazar la compra.
- Evaluar o perfilar a personas (riesgo crediticio, límites de crédito, acceso a productos): el modelo
  puntúa transacciones, no clientes.
- Datos de otros emisores, países o períodos sin validarlo antes.
- Transacciones que no pasen por la misma transformación PCA: el modelo no acepta las variables originales.
- Decidir con la probabilidad sin calibrar del modelo base: el umbral solo es válido con la probabilidad
  calibrada.

## Factores y desagregación

El desempeño se desagrega por los factores que el dataset permite examinar: tramo de monto, franja horaria
y día. No hay atributos demográficos de los titulares, así que no se puede desagregar por grupos
protegidos. La hora se deriva de `Time` suponiendo que el segundo 0 es la medianoche.

Las dos tablas siguientes son del **test reservado** (56.746 transacciones, 95 fraudes): recall con el
umbral de Bayes e intervalo de Wilson al 95 % (`resultados/bloque2_segmentos_monto.csv` y
`resultados/bloque2_segmentos_franja.csv`).

| Tramo de monto | Transacciones | Fraudes | Tasa de fraude (%) | TP | FN | FP | Recall | IC 95 % | Precisión |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ≤ 1 | 6.202 | 35 | 0,564 | 27 | 8 | 7 | 0,771 | 0,610 – 0,879 | 0,794 |
| (1, 10] | 13.974 | 12 | 0,086 | 7 | 5 | 2 | 0,583 | 0,320 – 0,807 | 0,778 |
| (10, 100] | 25.367 | 22 | 0,087 | 22 | 0 | 8 | 1,000 | 0,851 – 1,000 | 0,733 |
| (100, 500] | 9.370 | 14 | 0,149 | 11 | 3 | 3 | 0,786 | 0,524 – 0,924 | 0,786 |
| > 500 | 1.833 | 12 | 0,655 | 8 | 4 | 5 | 0,667 | 0,391 – 0,862 | 0,615 |
| Total | 56.746 | 95 | 0,167 | 75 | 20 | 25 | 0,789 | 0,697 – 0,859 | 0,750 |

| Franja horaria | Transacciones | Fraudes | Tasa de fraude (%) | TP | FN | FP | Recall | IC 95 % | Precisión |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 00–05 | 4.892 | 27 | 0,552 | 24 | 3 | 5 | 0,889 | 0,719 – 0,961 | 0,828 |
| 06–11 | 14.063 | 19 | 0,135 | 19 | 0 | 7 | 1,000 | 0,832 – 1,000 | 0,731 |
| 12–17 | 19.284 | 30 | 0,156 | 19 | 11 | 6 | 0,633 | 0,455 – 0,781 | 0,760 |
| 18–23 | 18.507 | 19 | 0,103 | 13 | 6 | 7 | 0,684 | 0,460 – 0,846 | 0,650 |

- Por día, en test (`resultados/bloque2_recall_por_dia.csv`): recall 0,786 el día 0 (56 fraudes) y
  0,795 el día 1 (39 fraudes).
- Pruebas de permutación de la diferencia de recall entre segmentos en test
  (`resultados/bloque2_pruebas_permutacion.csv`): tramo de monto p = 0,039; franja horaria p = 0,004.
- Estabilidad entre conjuntos (`resultados/bloque2_estabilidad_decision_test.csv`), comparando decisión
  y test por separado: el recall de 12–17 h es 0,833 en decisión y 0,633 en test. El tramo (1, 10] queda
  bajo en ambos: 0,615 en decisión y 0,583 en test.
- Variables que más pesan (no es una cifra por segmento): en importancia por permutación sobre el test
  (`resultados/bloque3_importancia_permutacion_top10.csv`), V14 (caída de AP 0,296) y V4 (0,080); en SHAP,
  sobre una muestra del test con sus 95 fraudes y 1.905 legítimas (`resultados/bloque4_importancia_shap.csv`),
  V4 (media |φ| 0,894) y V14 (0,835).

## Métricas y desempeño

La métrica principal es la AP (área bajo la curva precisión-recall), porque el fraude es el 0,167 % de las
transacciones (473 de 283.726, calculado de `metadata.json`). Fuente: `artefactos/metadata.json`.

| Métrica | Decisión | Test reservado |
| --- | --- | --- |
| AP | 0,820995 | 0,817874 |
| ROC-AUC | 0,975066 | 0,975375 |
| Brier sin calibrar | 0,000629 | 0,000644 |
| Brier calibrado (Platt) | 0,000440 | 0,000494 |

| Conjunto | Umbral | TN | FP | FN | TP | Precisión | Recall | Costo |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Decisión | 0,5 | 45.311 | 10 | 12 | 63 | 0,863 | 0,840 | 1.565,18 |
| Decisión | 0,038091 (Bayes) | 45.302 | 19 | 12 | 63 | 0,768 | 0,840 | 1.610,18 |
| Test | 0,5 | 56.643 | 8 | 21 | 74 | 0,902 | 0,779 | 2.691,56 |
| Test | 0,038091 (Bayes) | 56.626 | 25 | 20 | 75 | 0,750 | 0,789 | 2.650,30 |

El costo usa FN = 126,26 y FP = 5. Con el monto real de cada fraude no detectado y 5 por falsa alarma
(`resultados/bloque2_umbrales.csv`), el costo en test es 3.832,56 con el umbral 0,5 y 3.913,80 con el de
Bayes.

## Datos de entrenamiento y evaluación

Dataset Credit Card Fraud Detection (ULB), archivo `creditcard.csv` con SHA-256
`76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`. Tras eliminar las filas duplicadas
exactas quedan 283.726 transacciones y 473 fraudes. `V1` a `V28` son componentes PCA entregados ya
transformados por el proveedor.

La partición es estratificada por la clase y usa los mismos índices en todos los bloques
(`artefactos/indices_particion.npz`):

| Conjunto | Uso | Transacciones | Fraudes |
| --- | --- | --- | --- |
| Ajuste | Entrenar el modelo base | 136.188 | 227 |
| Calibración | Ajustar Platt | 45.396 | 76 |
| Decisión | Revisar el umbral y la calibración | 45.396 | 75 |
| Test reservado | Evaluación final | 56.746 | 95 |

## Consideraciones éticas

El modelo no usa atributos protegidos, pero eso no garantiza equidad: los errores pueden concentrarse en
ciertos montos u horarios.

- Gran parte de la asimetría entre segmentos es riesgo real. En test, la tasa de fraude varía 7,6 veces
  entre tramos de monto (0,655 % en > 500 frente a 0,086 % en (1, 10]) y 5,4 veces entre franjas horarias
  (0,552 % frente a 0,103 %), calculado de `resultados/bloque2_segmentos_*.csv`.
- Brecha atribuible al modelo: en la unión de decisión y test (102.142 transacciones, 170 fraudes;
  `resultados/bloque5_diagnostico_monto_evaluacion.csv`), el tramo (1, 10] tiene 25 fraudes, recall 0,60
  (IC 0,41–0,77) y AP 0,60, con calibración correcta (O/E 1,17, IC 0,76–1,73). Además, el conjunto de
  ajuste tiene solo 33 fraudes de ese tramo. Algo parecido ocurre en > 500: en la misma unión tiene
  16 fraudes y AUC 0,94, y el ajuste tiene solo 15 fraudes de ese tramo.
- Cambiar los costos no corrige la brecha (`resultados/bloque5_contrafactual_costos.csv`): valorar cada
  fraude por su monto no recupera ningún fraude de más de 100, ni en test ni en la unión de decisión y
  test. Además, deja de detectar 13 fraudes de hasta 10 en test y 28 en la unión de decisión y test. Este
  contrafactual es un análisis: el modelo y su umbral no cambian.
- El dataset no tiene atributos de los titulares, así que no se puede auditar si algún segmento se asocia
  con características protegidas.
- Impacto de los errores: un falso negativo deja pasar un fraude; un falso positivo puede bloquear por un
  tiempo una compra legítima. La revisión humana obligatoria mitiga el segundo.
- Privacidad: PCA no es anonimización, porque es reversible para quien tenga las cargas, y `Time` y
  `Amount` vienen en claro. El 96,9 % de las transacciones es única por el par (`Time`, `Amount`), según la salida del bloque 5 en el
  notebook de entrega.
- Responsabilidades del equipo: registrar solo lo indispensable, controlar el acceso a datos, artefactos y
  registro de modelos, y no intentar reidentificar a titulares.

## Advertencias y limitaciones

- Ventana temporal corta: dos días de transacciones. La partición aleatoria no mide el desempeño en
  períodos futuros; hace falta validación temporal y monitoreo de deriva (bloque 8).
- Pocos fraudes: con 95 fraudes en test, cada fraude detectado o perdido mueve el recall en 1,05 puntos
  (1/95). Los intervalos por segmento son anchos.
- Costos supuestos: FP = 5 y FN = 126,26 son supuestos del equipo, y el umbral depende de ellos.
- Fraudes fuera del alcance del umbral: 17 de los 20 fraudes no detectados en test tienen p < 0,001
  (`resultados/bloque2_fn_bayes.csv`; el mínimo es 0,000289), así que bajar el umbral no los recupera.
- Techo de la calibración: la probabilidad calibrada no supera σ(−(a + b)) = 0,857 (calculado con a y b
  de `metadata.json`). El fraude de mayor confianza en test queda en 0,857430
  (`resultados/bloque4_lime_resumen.csv`).
- Interpretabilidad limitada: `V1` a `V28` no tienen significado de negocio, y LIME ajusta mal sobre la
  probabilidad calibrada (R² local entre 0,013 y 0,019 en `resultados/bloque4_lime_resumen.csv`).
- Calibración: Platt se ajustó con 76 fraudes. Si cambia la prevalencia del fraude, hay que recalibrar y
  revisar el umbral.
- Reproducibilidad: los artefactos oficiales se generaron en Linux; en Windows, XGBoost entrena árboles
  distintos con las mismas versiones y semilla (Anexo B, B.6).
- El modelo está en etapa staging y requiere la aprobación del equipo antes de pasar a producción.
