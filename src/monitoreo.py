"""Monitoreo de deriva de datos (Unidad 3, bloque 8): Population Stability Index (PSI).

El PSI compara la distribución de una variable en producción con la de entrenamiento, sin necesitar
etiquetas. Los bines se definen con los cuantiles de la referencia (el conjunto de ajuste), y las
proporciones se acotan por abajo para evitar divisiones por cero.
"""

import numpy as np

UMBRAL_ALERTA = 0.10          # PSI >= 0,10: deriva moderada, conviene inspeccionar
UMBRAL_REENTRENAMIENTO = 0.25  # PSI >= 0,25: deriva significativa, disparar reentrenamiento


def psi(referencia, actual, n_bins=10, minimo=1e-5):
    """PSI entre una muestra de referencia (entrenamiento) y una muestra actual (producción).

    Los bordes de los bines son los cuantiles de `referencia`; los extremos se abren a ±infinito para
    que los valores fuera del rango de entrenamiento cuenten en el primer o el último bin. Los bordes
    repetidos (variables con mucha masa en un mismo valor, como montos de 1) se unifican, por lo que
    puede haber menos de `n_bins` bines. Las proporciones menores que `minimo` se reemplazan por
    `minimo`.
    """
    referencia = np.asarray(referencia, dtype=float)
    actual = np.asarray(actual, dtype=float)
    for nombre, valores in (('referencia', referencia), ('actual', actual)):
        if valores.ndim != 1 or len(valores) == 0:
            raise ValueError(f'{nombre} debe ser un vector no vacío.')
        if not np.isfinite(valores).all():
            raise ValueError(f'{nombre} contiene valores faltantes o no finitos.')
    bordes = np.unique(np.quantile(referencia, np.linspace(0, 1, n_bins + 1)))
    bordes[0], bordes[-1] = -np.inf, np.inf
    p_ref = np.histogram(referencia, bins=bordes)[0] / len(referencia)
    p_act = np.histogram(actual, bins=bordes)[0] / len(actual)
    p_ref, p_act = np.maximum(p_ref, minimo), np.maximum(p_act, minimo)
    return float(np.sum((p_act - p_ref) * np.log(p_act / p_ref)))


def estado_psi(valor):
    """Clasifica un PSI con los umbrales convencionales: 'Estable', 'Alerta' o 'Reentrenar'."""
    if valor >= UMBRAL_REENTRENAMIENTO:
        return 'Reentrenar'
    if valor >= UMBRAL_ALERTA:
        return 'Alerta'
    return 'Estable'
