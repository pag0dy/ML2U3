"""Monitoreo de deriva de datos (Unidad 3, bloque 8): Population Stability Index (PSI).

El PSI compara la distribución de una variable en producción con la de entrenamiento, sin necesitar
etiquetas. Los bines se definen con los cuantiles de la referencia (el conjunto de ajuste), y las
proporciones se acotan por abajo para evitar divisiones por cero.

Por qué el PSI y no una métrica de desempeño: en fraude las etiquetas (contracargos) llegan con días o
semanas de retraso, así que el recall o el AUC avisarían demasiado tarde. El PSI solo necesita las
variables de entrada y el puntaje, que están disponibles apenas llega cada lote.
"""

import numpy as np

# Umbrales convencionales de la industria (p. ej., en scorecards de riesgo de crédito): por debajo de
# 0,10 la distribución se considera estable; entre 0,10 y 0,25 hay un cambio moderado que merece
# inspección; desde 0,25 el cambio es grande y se evalúa reentrenar. No salen de los datos de este
# proyecto: son una convención y deben ajustarse a la tolerancia al riesgo y al costo de reentrenar.
UMBRAL_ALERTA = 0.10          # PSI >= 0,10: deriva moderada, conviene inspeccionar
UMBRAL_REENTRENAMIENTO = 0.25  # PSI >= 0,25: deriva significativa, disparar reentrenamiento


def psi(referencia, actual, n_bins=10, minimo=1e-5):
    """PSI entre una muestra de referencia (entrenamiento) y una muestra actual (producción).

    PSI = suma sobre los bines de (p_actual - p_referencia) * ln(p_actual / p_referencia). Vale 0 si las
    dos distribuciones coinciden y crece con la diferencia; cada término es >= 0, por lo que el PSI nunca
    es negativo.

    Los bordes de los bines son los cuantiles de `referencia`; los extremos se abren a ±infinito para
    que los valores fuera del rango de entrenamiento cuenten en el primer o el último bin. Los bordes
    repetidos (variables con mucha masa en un mismo valor, como montos de 1) se unifican, por lo que
    puede haber menos de `n_bins` bines. Las proporciones menores que `minimo` se reemplazan por
    `minimo`.
    """
    referencia = np.asarray(referencia, dtype=float)
    actual = np.asarray(actual, dtype=float)
    # Se rechazan vectores vacíos, de otra dimensión y valores no finitos: un NaN o un infinito se
    # descartaría en silencio al contar en los bines y subestimaría la deriva.
    for nombre, valores in (('referencia', referencia), ('actual', actual)):
        if valores.ndim != 1 or len(valores) == 0:
            raise ValueError(f'{nombre} debe ser un vector no vacío.')
        if not np.isfinite(valores).all():
            raise ValueError(f'{nombre} contiene valores faltantes o no finitos.')
    # Bines por cuantiles de la REFERENCIA (no de la muestra actual): así cada bin contiene ~1/n_bins de
    # los datos de entrenamiento y el PSI mide cuánto se redistribuye la masa respecto de ese reparto.
    # Con bines de ancho fijo, una variable muy asimétrica como Amount dejaría casi todos los datos en
    # uno o dos bines. np.unique elimina bordes repetidos (variables con mucha masa en un mismo valor,
    # como montos de 1, donde varios cuantiles coinciden): hay menos bines, y los datos con ese valor
    # caen todos en el mismo, de modo que el PSI puede subir a saltos.
    bordes = np.unique(np.quantile(referencia, np.linspace(0, 1, n_bins + 1)))
    # Los extremos se abren a ±infinito: un valor fuera del rango de entrenamiento (p. ej., un monto
    # mayor que el máximo del ajuste) cuenta en el primer o el último bin y no se pierde, que es
    # justamente lo que ocurre cuando hay deriva.
    bordes[0], bordes[-1] = -np.inf, np.inf
    p_ref = np.histogram(referencia, bins=bordes)[0] / len(referencia)
    p_act = np.histogram(actual, bins=bordes)[0] / len(actual)
    # Un bin vacío en alguna de las dos muestras haría log(0) o dividir por 0. Se acota la proporción
    # por abajo con un valor muy pequeño (epsilon): el término de ese bin pasa a ser grande pero
    # finito, y sigue indicando que la distribución cambió sin romper el cálculo.
    p_ref, p_act = np.maximum(p_ref, minimo), np.maximum(p_act, minimo)
    return float(np.sum((p_act - p_ref) * np.log(p_act / p_ref)))


def estado_psi(valor):
    """Clasifica un PSI con los umbrales convencionales: 'Estable', 'Alerta' o 'Reentrenar'.

    Se evalúa de mayor a menor gravedad para que un valor que supera 0,25 no quede en 'Alerta'. Los
    umbrales son inclusivos (PSI >= umbral), como en la regla del informe.
    """
    if valor >= UMBRAL_REENTRENAMIENTO:
        return 'Reentrenar'
    if valor >= UMBRAL_ALERTA:
        return 'Alerta'
    return 'Estable'
