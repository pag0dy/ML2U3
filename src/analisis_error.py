"""Funciones del análisis de error por segmentos (bloque 2), reutilizadas en el bloque 5 (ética).

Los tramos de monto y las franjas horarias se definen con cortes fijos de negocio, no aprendidos de los
datos, para que el mismo segmento signifique lo mismo en ajuste, decisión y test (y en producción).

Uso típico desde un notebook de la carpeta `notebooks/`:

    from src.analisis_error import agregar_segmentos, metricas_por_segmento
    T = agregar_segmentos(X_test).assign(y=y_test.to_numpy(), p=p_test)
    metricas_por_segmento(T, 'tramo_monto', umbrales={'0,5': .5, 'Bayes': art['umbral']})
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, norm

# Tramos de Amount (unidades monetarias del dataset). El primer tramo incluye los montos 0, que en
# fraude suelen ser pruebas de tarjeta ("card testing") y no compras reales.
CORTES_MONTO = [-np.inf, 1, 10, 100, 500, np.inf]
ETIQUETAS_MONTO = ['≤1', '(1, 10]', '(10, 100]', '(100, 500]', '>500']

# Franjas de la hora del día derivada de Time (segundos desde la primera transacción del dataset).
CORTES_FRANJA = [-1, 5, 11, 17, 23]
ETIQUETAS_FRANJA = ['00–05', '06–11', '12–17', '18–23']


def hora_del_dia(time):
    """Hora del día (0–23) derivada de `Time`, suponiendo que el segundo 0 corresponde a las 00:00.

    El dataset solo informa segundos transcurridos desde la primera transacción (dos días de
    septiembre de 2013). El supuesto se respalda en que el volumen cae a su mínimo entre las 1 y las 5 h.
    """
    return (np.asarray(time, dtype=float) // 3600 % 24).astype(int)


def agregar_segmentos(X):
    """Devuelve una copia de `X` con las columnas `hora`, `tramo_monto` y `franja_horaria`."""
    salida = X.copy()
    salida['hora'] = hora_del_dia(salida['Time'])
    salida['tramo_monto'] = pd.cut(salida['Amount'], CORTES_MONTO, labels=ETIQUETAS_MONTO, right=True)
    salida['franja_horaria'] = pd.cut(salida['hora'], CORTES_FRANJA, labels=ETIQUETAS_FRANJA)
    if salida[['tramo_monto', 'franja_horaria']].isna().any().any():
        raise ValueError('Hay transacciones sin segmento: revisar los cortes.')
    return salida


def intervalo_wilson(exitos, total, confianza=.95):
    """Intervalo de Wilson para una proporción. Con `total = 0` devuelve (nan, nan).

    Se usa en lugar del intervalo normal porque los segmentos tienen pocos fraudes (10 a 35) y
    proporciones cercanas a 0 o 1, donde el intervalo normal se sale de [0, 1].
    """
    if total == 0:
        return float('nan'), float('nan')
    z = norm.ppf(1 - (1 - confianza) / 2)
    p = exitos / total
    centro = (p + z**2 / (2 * total)) / (1 + z**2 / total)
    radio = z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / (1 + z**2 / total)
    return float(max(0., centro - radio)), float(min(1., centro + radio))


def metricas_por_segmento(T, segmento, umbrales, col_y='y', col_p='p', confianza=.95):
    """Tabla de desempeño por segmento para uno o más umbrales (regla: fraude si p >= umbral).

    `T` debe tener las columnas `segmento`, `col_y` (0/1) y `col_p` (probabilidad calibrada).
    Para cada segmento y umbral informa: transacciones, fraudes, tasa de fraude real, TP, FN, FP,
    recall con su intervalo de Wilson, FNR (= 1 − recall), precisión y tasa de alertas.
    Agrega una fila "Total" con el conjunto completo.
    """
    filas = []
    grupos = [(str(nombre), datos) for nombre, datos in T.groupby(segmento, observed=True)]
    grupos.append(('Total', T))
    for nombre_umbral, umbral in umbrales.items():
        for nombre, datos in grupos:
            y = datos[col_y].to_numpy().astype(int)
            pred = datos[col_p].to_numpy() >= umbral
            tp = int((pred & (y == 1)).sum())
            fn = int((~pred & (y == 1)).sum())
            fp = int((pred & (y == 0)).sum())
            fraudes = tp + fn
            recall = tp / fraudes if fraudes else float('nan')
            li, ls = intervalo_wilson(tp, fraudes, confianza)
            filas.append({
                'Umbral': nombre_umbral, 'Segmento': nombre,
                'Transacciones': len(datos), 'Fraudes': fraudes,
                'Tasa de fraude (%)': 100 * fraudes / len(datos),
                'TP': tp, 'FN': fn, 'FP': fp,
                'Recall': recall, 'Recall IC inf': li, 'Recall IC sup': ls,
                'FNR': 1 - recall if fraudes else float('nan'),
                'Precisión': tp / (tp + fp) if (tp + fp) else float('nan'),
                'Alertas por 1.000': 1000 * (tp + fp) / len(datos),
            })
    return pd.DataFrame(filas).set_index(['Umbral', 'Segmento'])


def prueba_permutacion_recall(segmentos, detectado, n_permutaciones=10_000, semilla=42):
    """Prueba de permutación de homogeneidad del recall entre segmentos.

    Considera solo los fraudes: `segmentos` es la etiqueta de segmento de cada fraude y `detectado`
    indica si el modelo lo detectó. H0: la probabilidad de detección no depende del segmento. El
    estadístico es el chi-cuadrado de la tabla segmentos × (detectado, no detectado); su distribución
    bajo H0 se obtiene permutando las etiquetas de segmento, porque con 10 a 35 fraudes por segmento
    la aproximación chi-cuadrado asintótica no es confiable.

    Devuelve (estadístico observado, valor p de permutación).
    """
    segmentos = pd.Series(np.asarray(segmentos)).astype(str).to_numpy()
    detectado = np.asarray(detectado, dtype=bool)
    if len(segmentos) != len(detectado):
        raise ValueError('segmentos y detectado deben tener la misma longitud.')

    def estadistico(etiquetas):
        tabla = pd.crosstab(etiquetas, detectado).reindex(columns=[False, True], fill_value=0)
        if (tabla.sum(axis=0) == 0).any():
            return 0.
        return float(chi2_contingency(tabla.to_numpy(), correction=False)[0])

    observado = estadistico(segmentos)
    rng = np.random.default_rng(semilla)
    mayores = sum(estadistico(rng.permutation(segmentos)) >= observado - 1e-12
                  for _ in range(n_permutaciones))
    return observado, (mayores + 1) / (n_permutaciones + 1)


def costo_real(y, p, monto, umbral, costo_fp):
    """Costo con el monto real de cada fraude no detectado (en vez del costo FN promedio de la U2).

    `umbral` puede ser un escalar o un vector (un umbral por transacción). Devuelve un dict con FN, FP,
    pérdida por fraudes no detectados (suma de Amount), costo de revisión (FP × costo_fp) y total.
    """
    y = np.asarray(y).astype(int)
    pred = np.asarray(p, dtype=float) >= np.asarray(umbral, dtype=float)
    monto = np.asarray(monto, dtype=float)
    fn = ~pred & (y == 1)
    fp = pred & (y == 0)
    perdida = float(monto[fn].sum())
    revision = float(fp.sum() * costo_fp)
    return {'FN': int(fn.sum()), 'FP': int(fp.sum()), 'Pérdida FN (monto real)': perdida,
            'Costo revisión FP': revision, 'Costo total real': perdida + revision}
