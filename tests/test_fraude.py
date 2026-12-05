"""Pruebas mínimas de src/fraude.py. No requieren creditcard.csv."""

import numpy as np
import pytest

from src.fraude import (
    COLUMNAS, COSTO_FP, evaluar_operacion, tabla_costos_umbrales, umbral_bayes, validar_entradas,
)


def test_columnas_30_en_orden():
    assert len(COLUMNAS) == 30
    assert COLUMNAS[0] == 'Time' and COLUMNAS[-1] == 'Amount'
    assert COLUMNAS[1:29] == [f'V{i}' for i in range(1, 29)]
    assert 'Class' not in COLUMNAS


def test_umbral_bayes():
    assert umbral_bayes(costo_fn=5., costo_fp=5.) == pytest.approx(.5)
    assert umbral_bayes(costo_fn=95., costo_fp=5.) == pytest.approx(.05)
    # Valor de la U2: costo FN = media de Amount de los fraudes de ajuste.
    assert umbral_bayes(126.264934, COSTO_FP) == pytest.approx(0.038091, abs=1e-6)


def test_evaluar_operacion_caso_a_mano():
    y = [0, 0, 0, 1, 1]
    p = [.10, .40, .60, .30, .90]
    # Con umbral 0,5: predicciones 0, 0, 1, 0, 1 -> TN=2, FP=1, FN=1, TP=1.
    op = evaluar_operacion(y, p, umbral=.5, costo_fn=10., costo_fp=1.)
    assert (op['TN'], op['FP'], op['FN'], op['TP']) == (2, 1, 1, 1)
    assert op['Precisión'] == pytest.approx(.5)
    assert op['Recall'] == pytest.approx(.5)
    assert op['Costo'] == pytest.approx(1 * 10. + 1 * 1.)


def test_evaluar_operacion_regla_mayor_o_igual():
    # Una probabilidad igual al umbral se clasifica como fraude.
    op = evaluar_operacion([1, 0], [.5, .49], umbral=.5, costo_fn=10., costo_fp=1.)
    assert (op['TN'], op['FP'], op['FN'], op['TP']) == (1, 0, 0, 1)


def test_tabla_costos_umbrales_coincide_con_evaluar_operacion():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 50)
    p = rng.random(50)
    tabla = tabla_costos_umbrales(y, p, costo_fn=10., costo_fp=1.)
    for _, fila in tabla.sample(10, random_state=0).iterrows():
        op = evaluar_operacion(y, p, fila.Umbral, costo_fn=10., costo_fp=1.)
        assert (op['FN'], op['FP']) == (fila.FN, fila.FP)
        assert op['Costo'] == pytest.approx(fila.Costo)


@pytest.mark.parametrize('y, p', [
    ([0, 1], [.2]),                 # longitudes distintas
    ([], []),                       # vacíos
    ([0, 2], [.2, .3]),             # etiqueta no binaria
    ([0, 1], [.2, 1.5]),            # probabilidad > 1
    ([0, 1], [-.1, .3]),            # probabilidad < 0
    ([0, 1], [np.nan, .3]),         # no finita
    ([[0, 1]], [[.2, .3]]),         # no es vector
])
def test_validar_entradas_rechaza_invalidas(y, p):
    with pytest.raises(ValueError):
        validar_entradas(y, p)


def test_validar_entradas_acepta_validas():
    y, p = validar_entradas([0, 1, 1], [0., .5, 1.])
    assert y.dtype.kind == 'i' and p.dtype == float
