"""Funciones compartidas del trabajo de la Unidad 3 (detección de fraude con tarjeta de crédito).

Reúne la carga de datos, la partición de la U2, la definición del modelo final (XGBoost ponderado),
las funciones de costos y la carga de los artefactos generados por
`notebooks/00_reproduccion_u2.ipynb`. Todo el código del modelo, la partición y los costos se copió
de la U2 sin cambios de comportamiento: el objetivo es reproducir exactamente el mismo modelo.

Uso típico desde un notebook de la carpeta `notebooks/`:

    import sys; sys.path.append('..')
    from src.fraude import cargar_datos, particionar, obtener_conjuntos, cargar_artefactos
    df = cargar_datos()
    X_fit, y_fit, X_cal, y_cal, X_dec, y_dec, X_test, y_test = obtener_conjuntos(df, particionar(df))
    art = cargar_artefactos()
"""

import hashlib
import json
import os
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

SEED = 42
N_JOBS = 4
COLUMNAS = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
OBJETIVO = 'Class'
SHA256_ESPERADO = '76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89'
COSTO_FP = 5.0

RAIZ_REPO = Path(__file__).resolve().parent.parent
RUTA_ARTEFACTOS = RAIZ_REPO / 'artefactos'
RUTA_MODELO = RUTA_ARTEFACTOS / 'modelo_final.joblib'
RUTA_MODELO_BASE = RUTA_ARTEFACTOS / 'modelo_base.ubj'
RUTA_INDICES = RUTA_ARTEFACTOS / 'indices_particion.npz'
RUTA_METADATA = RUTA_ARTEFACTOS / 'metadata.json'

# Hiperparámetros de nuevo_xgb(ponderado=True, crecimiento='depthwise') en la U2.
# scale_pos_weight no va aquí: se calcula con y_fit (n_negativos / n_positivos).
HIPERPARAMETROS_XGB = dict(
    n_estimators=300, max_depth=4, max_leaves=16,
    learning_rate=.05, subsample=.8, colsample_bytree=.8,
    reg_lambda=1., min_child_weight=1.,
    grow_policy='depthwise', tree_method='hist', objective='binary:logistic',
    eval_metric='logloss', random_state=SEED, n_jobs=N_JOBS,
)

# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------


def sha256_archivo(ruta):
    """Calcula el SHA-256 de un archivo leyéndolo por bloques de 1 MB."""
    digest = hashlib.sha256()
    with Path(ruta).open('rb') as archivo:
        for bloque in iter(lambda: archivo.read(1024 * 1024), b''):
            digest.update(bloque)
    return digest.hexdigest()


def resolver_csv():
    """Devuelve la ruta de creditcard.csv.

    Orden de búsqueda: la variable de entorno CREDITCARD_CSV, luego `data/creditcard.csv` en la raíz
    del repositorio (no en el directorio de trabajo) y por último `creditcard.csv` en el directorio de
    trabajo (junto al notebook).
    """
    configurada = os.environ.get('CREDITCARD_CSV')
    if configurada:
        ruta = Path(configurada).expanduser()
        if not ruta.is_file():
            raise FileNotFoundError(f'CREDITCARD_CSV no existe: {ruta}')
        return ruta.resolve()
    candidatas = [RAIZ_REPO / 'data' / 'creditcard.csv', Path.cwd() / 'creditcard.csv']
    for ruta in candidatas:
        if ruta.is_file():
            return ruta.resolve()
    raise FileNotFoundError(
        'No se encontró creditcard.csv. Colóquelo en data/creditcard.csv o configure CREDITCARD_CSV.')


def huellas_filas(features):
    """Huella (hash) de cada fila según todas sus características, para auditar cruces entre conjuntos."""
    return pd.util.hash_pandas_object(features, index=False)


def cargar_datos(verificar_hash=True, ruta=None):
    """Carga creditcard.csv, lo valida y elimina las filas duplicadas exactas, como en la U2.

    Validaciones: SHA-256 (opcional), columnas esperadas, ausencia de faltantes y de valores no finitos,
    presencia de las dos clases, ausencia de características idénticas con etiquetas contradictorias y
    unicidad de las huellas de filas.

    Devuelve `df` sin duplicados, con el índice reiniciado, las columnas en el orden
    `Time, V1..V28, Amount, Class` y `Class` como int.
    """
    ruta = Path(ruta) if ruta is not None else resolver_csv()
    if verificar_hash:
        obtenido = sha256_archivo(ruta)
        if obtenido != SHA256_ESPERADO:
            raise ValueError(f'SHA-256 inesperado para {ruta}: {obtenido} (esperado {SHA256_ESPERADO}).')
    df_raw = pd.read_csv(ruta)
    esperadas = COLUMNAS + [OBJETIVO]
    if set(df_raw.columns) != set(esperadas):
        raise ValueError('El CSV no tiene las columnas esperadas para creditcard.csv.')
    df_raw = df_raw[esperadas]
    if df_raw.isna().any().any() or not np.isfinite(df_raw.to_numpy()).all():
        raise ValueError('Hay datos faltantes o no finitos: definir su tratamiento antes de continuar.')
    if set(df_raw[OBJETIVO].unique()) != {0, 1}:
        raise ValueError('Class debe contener las dos clases 0 y 1.')
    df = df_raw.drop_duplicates().reset_index(drop=True)
    df[OBJETIVO] = df[OBJETIVO].astype(int)
    features = df[COLUMNAS]
    if features.duplicated().any():
        raise ValueError('Hay características idénticas con etiquetas contradictorias. Revisar o agrupar.')
    if not huellas_filas(features).is_unique:
        raise ValueError('Colisión de huellas: revisar la identificación de filas.')
    return df


# ---------------------------------------------------------------------------
# Partición
# ---------------------------------------------------------------------------


def particionar(df):
    """Reproduce la partición de la U2 sobre `df` sin duplicados (índices posicionales).

    80% desarrollo / 20% test; desarrollo se divide en 60% ajuste y 40% auxiliar, y el auxiliar en
    mitades de calibración y decisión (esta última división usa random_state = SEED + 1, como en la U2).
    Todas las divisiones son estratificadas por Class.

    Devuelve un dict con `idx_fit`, `idx_cal`, `idx_dec` e `idx_test`. Verifica que los conjuntos
    cubran todas las filas y que no compartan índices ni filas con las mismas características.
    """
    indices = np.arange(len(df))
    idx_desarrollo, idx_test = train_test_split(
        indices, test_size=.20, stratify=df[OBJETIVO], random_state=SEED)
    idx_fit, idx_aux = train_test_split(
        idx_desarrollo, test_size=.40, stratify=df[OBJETIVO].iloc[idx_desarrollo], random_state=SEED)
    idx_cal, idx_dec = train_test_split(
        idx_aux, test_size=.50, stratify=df[OBJETIVO].iloc[idx_aux], random_state=SEED + 1)
    particiones = {'idx_fit': idx_fit, 'idx_cal': idx_cal, 'idx_dec': idx_dec, 'idx_test': idx_test}

    if sum(len(v) for v in particiones.values()) != len(df):
        raise AssertionError('La partición no cubre todas las filas.')
    huellas = huellas_filas(df[COLUMNAS])
    for (na, ia), (nb, ib) in combinations(particiones.items(), 2):
        if set(ia) & set(ib):
            raise AssertionError(f'Cruce de índices: {na}/{nb}')
        if set(huellas.iloc[ia]) & set(huellas.iloc[ib]):
            raise AssertionError(f'Cruce de características: {na}/{nb}')
    return particiones


def obtener_conjuntos(df, indices):
    """Devuelve `X_fit, y_fit, X_cal, y_cal, X_dec, y_dec, X_test, y_test` a partir de los índices.

    `indices` es el dict de `particionar` o un npz cargado de `artefactos/indices_particion.npz`.
    Las X son DataFrames con las 30 columnas de `COLUMNAS`; las y son Series de enteros.
    """
    features, y = df[COLUMNAS], df[OBJETIVO]
    salida = []
    for nombre in ['idx_fit', 'idx_cal', 'idx_dec', 'idx_test']:
        ids = np.asarray(indices[nombre])
        salida += [features.iloc[ids], y.iloc[ids]]
    return tuple(salida)


# ---------------------------------------------------------------------------
# Modelo
# ---------------------------------------------------------------------------


class XGBConPesoPorFold(XGBClassifier):
    """XGBClassifier que fija scale_pos_weight = n_negativos / n_positivos con el `y` que recibe en fit.

    Copiado de la U2: así cada fold de la validación cruzada calcula su propio peso.
    """

    # Sin __init__ propio: se conserva la interfaz de parámetros y clonación de XGBoost.
    def fit(self, X, y, **kwargs):
        etiquetas = np.asarray(y)
        positivos = int((etiquetas == 1).sum())
        if positivos == 0:
            raise ValueError('El conjunto de ajuste no contiene fraudes.')
        self.set_params(scale_pos_weight=float((etiquetas == 0).sum() / positivos))
        return super().fit(X, y, **kwargs)


def nuevo_xgb_ponderado():
    """Modelo base de la U2 ("XGBoost ponderado"): profundidad 4 (hasta 16 hojas), 300 árboles."""
    return XGBConPesoPorFold(**HIPERPARAMETROS_XGB)


def peso_positivos(y):
    """scale_pos_weight usado por XGBConPesoPorFold: n_negativos / n_positivos."""
    etiquetas = np.asarray(y)
    return float((etiquetas == 0).sum() / (etiquetas == 1).sum())


def nuevo_xgb_fijo(scale_pos_weight):
    """XGBClassifier estándar con los hiperparámetros de la U2 y scale_pos_weight fijo.

    Con el peso calculado sobre y_fit equivale a `nuevo_xgb_ponderado()` y no depende de clases propias,
    por lo que se puede cargar con solo xgboost instalado.
    """
    return XGBClassifier(**HIPERPARAMETROS_XGB, scale_pos_weight=float(scale_pos_weight))


# ---------------------------------------------------------------------------
# Costos y operación (copiados de la U2)
# ---------------------------------------------------------------------------


def validar_entradas(y, p):
    """Valida que `y` sea binaria y `p` contenga probabilidades finitas en [0, 1], de igual longitud."""
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) != len(p) or len(y) == 0:
        raise ValueError('y y p deben ser vectores no vacíos de igual longitud.')
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError('Se requieren etiquetas binarias y probabilidades finitas en [0,1].')
    return y.astype(int), p


def tabla_costos_umbrales(y, p, costo_fn, costo_fp):
    """Costo para todos los umbrales donde cambian las predicciones (regla p >= umbral)."""
    y, p = validar_entradas(y, p)
    if not np.isfinite([costo_fn, costo_fp]).all() or costo_fn <= 0 or costo_fp <= 0:
        raise ValueError('Los costos deben ser positivos y finitos.')
    orden = np.argsort(p, kind='stable')
    ps, ys = p[orden], y[orden]
    umbrales = np.unique(np.r_[0., ps, np.nextafter(1., 2.)])
    corte = np.searchsorted(ps, umbrales, side='left')
    acum_pos = np.r_[0, np.cumsum(ys)]
    acum_neg = np.r_[0, np.cumsum(1 - ys)]
    fn = acum_pos[corte]
    fp = acum_neg[-1] - acum_neg[corte]
    return pd.DataFrame({'Umbral': umbrales, 'FN': fn, 'FP': fp,
                         'Costo': fn*costo_fn + fp*costo_fp})


def umbral_bayes(costo_fn, costo_fp):
    """Umbral de Bayes para probabilidades calibradas: costo_fp / (costo_fp + costo_fn)."""
    return costo_fp / (costo_fp + costo_fn)


def evaluar_operacion(y, p, umbral, costo_fn, costo_fp):
    """Matriz de confusión, precisión, recall y costo al predecir fraude si p >= umbral."""
    y, p = validar_entradas(y, p)
    pred = (p >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {'Umbral': float(umbral), 'TN': int(tn), 'FP': int(fp),
            'FN': int(fn), 'TP': int(tp),
            'Precisión': precision_score(y, pred, zero_division=0),
            'Recall': recall_score(y, pred, zero_division=0),
            'Costo': float(fn*costo_fn + fp*costo_fp)}


# ---------------------------------------------------------------------------
# Artefactos
# ---------------------------------------------------------------------------


def cargar_indices():
    """Carga los índices de la partición guardados en `artefactos/indices_particion.npz`."""
    if not RUTA_INDICES.is_file():
        raise FileNotFoundError(
            f'No existe {RUTA_INDICES}. Ejecute primero notebooks/00_reproduccion_u2.ipynb.')
    with np.load(RUTA_INDICES) as datos:
        return {nombre: datos[nombre] for nombre in datos.files}


def guardar_modelo(modelo, modelo_base, umbral, costo_fn, costo_fp, version,
                   ruta_modelo=RUTA_MODELO, ruta_base=RUTA_MODELO_BASE):
    """Guarda el modelo final en dos archivos portables entre sistemas operativos.

    El pickle de XGBoost es una copia de su memoria interna y no se puede cargar en otro sistema (un
    modelo guardado en Linux falla en Windows con "input stream corrupted"). Por eso:

    - `ruta_base` (`modelo_base.ubj`): el XGBoost sin calibrar, en el formato propio de XGBoost
      (UBJSON), que es portable y conserva exactamente las predicciones.
    - `ruta_modelo` (`modelo_final.joblib`): dict con el modelo calibrado (sin el XGBoost interno, que se
      vuelve a enlazar al cargar), el umbral, los costos, las columnas y la versión.
    """
    import joblib

    congelado = modelo.estimator
    if congelado.estimator is not modelo_base or any(
            c.estimator is not congelado for c in modelo.calibrated_classifiers_):
        raise ValueError('El modelo calibrado debe envolver a modelo_base con un único FrozenEstimator.')
    modelo_base.save_model(ruta_base)
    congelado.estimator = None
    try:
        joblib.dump({'modelo': modelo, 'umbral': float(umbral), 'costo_fn': float(costo_fn),
                     'costo_fp': float(costo_fp), 'columnas': list(COLUMNAS), 'version': version},
                    ruta_modelo)
    finally:
        congelado.estimator = modelo_base


def cargar_artefactos():
    """Carga el modelo final y su metadata desde `artefactos/`.

    Devuelve un dict con `modelo` (calibrado con Platt, el que se usa para decidir), `modelo_base`
    (XGBoost sin calibrar, necesario para SHAP), `umbral`, `costo_fn`, `costo_fp`, `columnas`,
    `version` y `metadata`. Verifica que los archivos coincidan con los SHA-256 de la metadata.
    """
    import joblib

    faltantes = [str(r) for r in (RUTA_MODELO, RUTA_MODELO_BASE, RUTA_METADATA) if not r.is_file()]
    if faltantes:
        raise FileNotFoundError(
            f'Faltan artefactos ({", ".join(faltantes)}). '
            'Ejecute primero notebooks/00_reproduccion_u2.ipynb.')
    metadata = json.loads(RUTA_METADATA.read_text(encoding='utf-8'))
    for ruta, esperado in metadata['artefacto']['sha256'].items():
        if sha256_archivo(RUTA_ARTEFACTOS / ruta) != esperado:
            raise ValueError(f'{ruta} no coincide con el SHA-256 de metadata.json.')
    paquete = joblib.load(RUTA_MODELO)
    # load_model recupera los árboles pero no los hiperparámetros de scikit-learn: se toman de la metadata.
    base = metadata['modelo_base']
    modelo_base = XGBClassifier(**base['hiperparametros'], scale_pos_weight=base['scale_pos_weight'])
    modelo_base.load_model(RUTA_MODELO_BASE)
    modelo = paquete['modelo']
    modelo.estimator.estimator = modelo_base
    claves = ['umbral', 'costo_fn', 'costo_fp', 'columnas', 'version']
    return {'modelo': modelo, 'modelo_base': modelo_base,
            **{clave: paquete[clave] for clave in claves}, 'metadata': metadata}
