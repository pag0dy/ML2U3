"""Pruebas de src/analisis_error.py. No requieren creditcard.csv."""

import numpy as np
import pandas as pd
import pytest

from src.analisis_error import (
    agregar_segmentos, costo_real, hora_del_dia, intervalo_wilson, metricas_por_segmento,
    prueba_permutacion_recall,
)


def test_hora_del_dia():
    assert list(hora_del_dia([0, 3599, 3600, 86_399, 86_400, 90_000])) == [0, 0, 1, 23, 0, 1]


def test_agregar_segmentos_bordes():
    X = pd.DataFrame({'Time': [0, 6 * 3600, 12 * 3600, 23 * 3600, 0, 0],
                      'Amount': [0., 1., 1.01, 100., 500., 500.01]})
    S = agregar_segmentos(X)
    assert list(S['tramo_monto'].astype(str)) == ['≤1', '≤1', '(1, 10]', '(10, 100]', '(100, 500]', '>500']
    assert list(S['franja_horaria'].astype(str)[:4]) == ['00–05', '06–11', '12–17', '18–23']
    assert 'tramo_monto' not in X.columns  # no modifica la entrada


def test_intervalo_wilson():
    li, ls = intervalo_wilson(0, 10)
    assert li == 0 and 0 < ls < .35
    li, ls = intervalo_wilson(10, 10)
    assert ls == pytest.approx(1.) and .65 < li < 1
    li, ls = intervalo_wilson(5, 10)
    assert li == pytest.approx(1 - ls)          # simétrico en p = 0,5
    assert np.isnan(intervalo_wilson(0, 0)[0])


def test_metricas_por_segmento_caso_a_mano():
    T = pd.DataFrame({'seg': ['a', 'a', 'a', 'b', 'b', 'b'],
                      'y':   [1, 1, 0, 1, 0, 0],
                      'p':   [.9, .2, .6, .4, .1, .45]})
    tabla = metricas_por_segmento(T, 'seg', {'0,5': .5, 'bajo': .3})
    a = tabla.loc[('0,5', 'a')]
    assert (a.TP, a.FN, a.FP) == (1, 1, 1) and a.Recall == pytest.approx(.5) and a.FNR == pytest.approx(.5)
    b_bajo = tabla.loc[('bajo', 'b')]
    assert (b_bajo.TP, b_bajo.FN, b_bajo.FP) == (1, 0, 1) and b_bajo.Precisión == pytest.approx(.5)
    total = tabla.loc[('0,5', 'Total')]
    assert (total.Transacciones, total.Fraudes, total.TP) == (6, 3, 1)


def test_prueba_permutacion_sin_diferencia_y_con_diferencia():
    seg = np.repeat(['a', 'b'], 30)
    _, p_igual = prueba_permutacion_recall(seg, np.tile([True, False], 30), n_permutaciones=500)
    _, p_distinto = prueba_permutacion_recall(seg, np.r_[np.ones(30, bool), np.zeros(30, bool)],
                                              n_permutaciones=500)
    assert p_igual > .5 and p_distinto < .01


def test_costo_real_umbral_escalar_y_vector():
    y, p, monto = [1, 1, 0, 0], [.9, .1, .8, .2], [100., 50., 10., 10.]
    r = costo_real(y, p, monto, umbral=.5, costo_fp=5.)
    assert (r['FN'], r['FP'], r['Pérdida FN (monto real)'], r['Costo revisión FP']) == (1, 1, 50., 5.)
    r_vec = costo_real(y, p, monto, umbral=[.5, .05, .9, .5], costo_fp=5.)
    assert (r_vec['FN'], r_vec['FP'], r_vec['Costo total real']) == (0, 0, 0.)
