"""Pruebas de src/operacion.py. No requieren creditcard.csv ni los artefactos."""

import numpy as np
import pandas as pd
import pytest

from src.fraude import COLUMNAS
from src.operacion import ColumnasEsperadas


def transaccion(**cambios):
    """Una transacción válida (todas las columnas en 0) con los cambios indicados."""
    fila = {c: 0.0 for c in COLUMNAS}
    fila.update(cambios)
    return pd.DataFrame([fila])


def test_entrada_valida_se_devuelve_con_las_30_columnas_en_orden():
    salida = ColumnasEsperadas().fit(transaccion()).transform(transaccion(Amount=12.5))
    assert list(salida.columns) == COLUMNAS
    assert salida['Amount'].iloc[0] == 12.5


def test_reordena_columnas_y_descarta_las_sobrantes():
    desordenada = transaccion()[COLUMNAS[::-1]].assign(extra=1.0)
    salida = ColumnasEsperadas().transform(desordenada)
    assert list(salida.columns) == COLUMNAS


def test_convierte_enteros_a_float():
    salida = ColumnasEsperadas().transform(transaccion().astype(int))
    assert (salida.dtypes == float).all()


def test_rechaza_columna_faltante():
    with pytest.raises(ValueError, match='Faltan columnas'):
        ColumnasEsperadas().transform(transaccion().drop(columns='V3'))


@pytest.mark.parametrize('valor', [np.nan, np.inf, -np.inf])
def test_rechaza_valores_faltantes_o_no_finitos(valor):
    with pytest.raises(ValueError, match='no finitos'):
        ColumnasEsperadas().transform(transaccion(Amount=valor))


@pytest.mark.parametrize('entrada', [np.zeros((1, 30)), {'Time': 0.0}, [[0.0] * 30]])
def test_rechaza_entradas_que_no_son_dataframe(entrada):
    with pytest.raises(TypeError, match='DataFrame'):
        ColumnasEsperadas().transform(entrada)


def test_nombres_de_columnas_de_salida():
    assert list(ColumnasEsperadas().get_feature_names_out()) == COLUMNAS
