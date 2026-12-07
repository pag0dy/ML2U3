"""Operacionalización del modelo de fraude (Unidad 3, bloque 7).

Reúne lo necesario para servir el modelo: la validación del esquema de entrada y, más adelante, el
armado del pipeline a partir de los artefactos de `src/fraude.py`.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.fraude import COLUMNAS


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
