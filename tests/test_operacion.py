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


# --- Pipeline armado desde los artefactos (se omite si no están en artefactos/) ---

from src.fraude import RUTA_METADATA, RUTA_MODELO, RUTA_MODELO_BASE  # noqa: E402
from src.operacion import cargar_pipeline  # noqa: E402

requiere_artefactos = pytest.mark.skipif(
    not all(r.is_file() for r in (RUTA_MODELO, RUTA_MODELO_BASE, RUTA_METADATA)),
    reason='Faltan los artefactos en artefactos/ (ver README).')


@requiere_artefactos
def test_pipeline_entrega_probabilidades_validas():
    servicio = cargar_pipeline()
    p = servicio['pipeline'].predict_proba(pd.concat([transaccion(), transaccion(Amount=500.0)]))
    assert p.shape == (2, 2)
    assert np.allclose(p.sum(axis=1), 1.0) and ((p >= 0) & (p <= 1)).all()


@requiere_artefactos
def test_pipeline_coincide_con_el_modelo_calibrado():
    from src.fraude import cargar_artefactos
    servicio = cargar_pipeline()
    X = pd.concat([transaccion(), transaccion(V14=-8.0, Amount=1.0)])
    esperado = cargar_artefactos()['modelo'].predict_proba(X)
    assert np.array_equal(servicio['pipeline'].predict_proba(X), esperado)


@requiere_artefactos
def test_pipeline_rechaza_entradas_invalidas():
    pipeline = cargar_pipeline()['pipeline']
    with pytest.raises(ValueError, match='Faltan columnas'):
        pipeline.predict_proba(transaccion().drop(columns='V3'))
    with pytest.raises(ValueError, match='no finitos'):
        pipeline.predict_proba(transaccion(Amount=np.nan))


@requiere_artefactos
def test_servicio_expone_version_umbral_y_huellas():
    servicio = cargar_pipeline()
    assert servicio['version'] == '1.0.0-u2'
    assert servicio['umbral'] == pytest.approx(0.038091, abs=1e-6)
    assert servicio['columnas'] == COLUMNAS
    assert set(servicio['sha256']) == {'modelo_final.joblib', 'modelo_base.ubj'}
