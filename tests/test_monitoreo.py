"""Pruebas de src/monitoreo.py. No requieren creditcard.csv ni los artefactos."""

import numpy as np
import pytest

from src.monitoreo import UMBRAL_ALERTA, UMBRAL_REENTRENAMIENTO, estado_psi, psi


def test_psi_de_una_muestra_consigo_misma_es_cero():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) == pytest.approx(0.0, abs=1e-12)


def test_psi_caso_calculado_a_mano():
    referencia = np.arange(1, 101)        # cuartiles: cada bin tiene el 25 %
    actual = np.arange(1, 26)             # todo cae en el primer bin
    esperado = (1 - .25) * np.log(1 / .25) + 3 * (1e-5 - .25) * np.log(1e-5 / .25)
    assert psi(referencia, actual, n_bins=4) == pytest.approx(esperado)


def test_psi_crece_con_el_desplazamiento_y_nunca_es_negativo():
    rng = np.random.default_rng(1)
    referencia = rng.normal(size=20000)
    valores = [psi(referencia, rng.normal(loc=d, size=20000)) for d in (0.0, 0.2, 0.5, 1.0)]
    assert all(v >= 0 for v in valores)
    assert valores == sorted(valores)
    assert valores[0] < UMBRAL_ALERTA <= valores[2] and valores[3] >= UMBRAL_REENTRENAMIENTO


def test_psi_cuenta_los_valores_fuera_del_rango_de_entrenamiento():
    referencia = np.arange(1, 101)
    assert psi(referencia, np.full(50, 1e6)) > UMBRAL_REENTRENAMIENTO


def test_psi_con_mucha_masa_en_un_valor_repetido_no_falla():
    referencia = np.r_[np.ones(900), np.arange(2, 102)]   # bordes repetidos en los cuantiles
    assert np.isfinite(psi(referencia, referencia * 1.1))


@pytest.mark.parametrize('referencia, actual', [
    ([], [1.0]), ([1.0], []), ([1.0, np.nan], [1.0]), ([1.0, 2.0], [np.inf]), ([[1.0, 2.0]], [1.0]),
])
def test_psi_rechaza_entradas_invalidas(referencia, actual):
    with pytest.raises(ValueError):
        psi(referencia, actual)


@pytest.mark.parametrize('valor, estado', [
    (0.0, 'Estable'), (0.0999, 'Estable'), (0.10, 'Alerta'), (0.2499, 'Alerta'),
    (0.25, 'Reentrenar'), (3.0, 'Reentrenar'),
])
def test_estado_psi_usa_los_umbrales_convencionales(valor, estado):
    assert estado_psi(valor) == estado
