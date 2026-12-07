"""Operacionalización del modelo de fraude (Unidad 3, bloque 7).

Reúne lo necesario para servir el modelo: la validación del esquema de entrada y, más adelante, el
armado del pipeline a partir de los artefactos de `src/fraude.py`.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from src.fraude import COLUMNAS, cargar_artefactos


class ColumnasEsperadas(BaseEstimator, TransformerMixin):
    """Paso de preprocesamiento del pipeline de servicio: valida el esquema de la transacción.

    El modelo no necesita escalado (son árboles), así que el preprocesamiento es validar la entrada.
    Comprueba que llegue un DataFrame con todas las columnas esperadas, descarta las que sobran, las
    ordena como en el entrenamiento, las convierte a `float` y rechaza valores faltantes o no
    finitos. Así se evita el desajuste entre entrenamiento y servicio (train-serve skew) por columnas
    desordenadas, ausentes o con valores inválidos.
    """

    def __init__(self, columnas=tuple(COLUMNAS)):
        self.columnas = columnas

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError('Se espera un DataFrame con las columnas de la transacción.')
        faltan = [c for c in self.columnas if c not in X.columns]
        if faltan:
            raise ValueError(f'Faltan columnas: {faltan}')
        Z = X.loc[:, list(self.columnas)].astype(float)
        if not np.isfinite(Z.to_numpy()).all():
            raise ValueError('Hay valores faltantes o no finitos.')
        return Z

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columnas, dtype=object)


def cargar_pipeline():
    """Arma el pipeline de servicio a partir de los artefactos de `artefactos/`.

    El pipeline completo es `ColumnasEsperadas` (validación del esquema) seguido del modelo calibrado
    (Platt) de la U2. Se arma al cargar, y no se serializa como un único archivo, porque el pickle de
    XGBoost no es portable entre sistemas operativos: los artefactos oficiales guardan el XGBoost en
    `.ubj` y el resto en `.joblib`, y `cargar_artefactos()` verifica sus SHA-256. Para el registro de
    modelos, la versión del servicio es la del conjunto de ambos archivos.

    Devuelve un dict con `pipeline` (usar `predict_proba`), `umbral`, `costo_fn`, `costo_fp`,
    `columnas`, `version` y `sha256` (huellas de los artefactos, tomadas de la metadata).
    """
    art = cargar_artefactos()
    columnas = tuple(art['columnas'])
    pipeline = Pipeline([('esquema', ColumnasEsperadas(columnas)), ('modelo', art['modelo'])])
    return {'pipeline': pipeline, 'umbral': art['umbral'], 'costo_fn': art['costo_fn'],
            'costo_fp': art['costo_fp'], 'columnas': list(columnas), 'version': art['version'],
            'sha256': dict(art['metadata']['artefacto']['sha256'])}
