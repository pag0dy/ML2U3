"""Pruebas de src/api.py. Las que usan el modelo se omiten si faltan los artefactos."""

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import crear_app
from src.fraude import COLUMNAS, RUTA_METADATA, RUTA_MODELO, RUTA_MODELO_BASE
from src.operacion import cargar_pipeline

requiere_artefactos = pytest.mark.skipif(
    not all(r.is_file() for r in (RUTA_MODELO, RUTA_MODELO_BASE, RUTA_METADATA)),
    reason='Faltan los artefactos en artefactos/ (ver README).')


def transaccion(**cambios):
    fila = {c: 0.0 for c in COLUMNAS}
    fila.update(cambios)
    return fila


def cliente_sin_modelo(tmp_path):
    def falla():
        raise FileNotFoundError('sin artefactos')
    return TestClient(crear_app(cargador=falla, ruta_log=tmp_path / 'log.jsonl'))


@pytest.fixture
def cliente(tmp_path):
    return TestClient(crear_app(ruta_log=tmp_path / 'log.jsonl'))


def test_sin_modelo_health_y_predict_responden_503(tmp_path):
    c = cliente_sin_modelo(tmp_path)
    assert c.get('/health').status_code == 503
    assert c.post('/predict', json=transaccion()).status_code == 503
    assert not (tmp_path / 'log.jsonl').exists()


@requiere_artefactos
def test_health_informa_version_y_huella(cliente):
    r = cliente.get('/health')
    assert r.status_code == 200
    assert r.json()['version_modelo'] == '1.0.0-u2' and len(r.json()['huella_modelo']) == 16


@requiere_artefactos
def test_predict_devuelve_probabilidad_alerta_y_version(cliente):
    tx = transaccion(V14=-8.0, Amount=1.0)
    r = cliente.post('/predict', json=tx)
    assert r.status_code == 200
    salida = r.json()
    esperado = cargar_pipeline()['pipeline'].predict_proba(pd.DataFrame([tx]))[0, 1]
    assert salida['probabilidad_fraude'] == pytest.approx(esperado, abs=1e-12)
    assert 0 <= salida['probabilidad_fraude'] <= 1
    assert salida['alerta'] == (salida['probabilidad_fraude'] >= salida['umbral'])
    assert salida['version_modelo'] == '1.0.0-u2'


@requiere_artefactos
@pytest.mark.parametrize('payload', [
    transaccion(Amount=-5.0),                      # monto negativo
    transaccion(Time=-1.0),                        # tiempo negativo
    {k: v for k, v in transaccion().items() if k != 'V3'},   # falta un campo
    {**transaccion(), 'extra': 1.0},               # campo no permitido
    {**transaccion(), 'V1': 'texto'},              # tipo inválido
    {'Time': 1.0, 'Amount': -5.0},                 # payload incompleto e inválido
])
def test_predict_rechaza_payloads_invalidos_con_422(cliente, tmp_path, payload):
    assert cliente.post('/predict', json=payload).status_code == 422
    assert not (tmp_path / 'log.jsonl').exists()


@requiere_artefactos
def test_registro_de_auditoria_una_linea_por_prediccion_sin_variables(cliente, tmp_path):
    ids = [cliente.post('/predict', json=transaccion(Amount=a)).json()['id_prediccion'] for a in (1.0, 99.5)]
    lineas = [json.loads(x) for x in (tmp_path / 'log.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [x['id_prediccion'] for x in lineas] == ids
    assert [x['Amount'] for x in lineas] == [1.0, 99.5]
    assert all({'version_modelo', 'huella_modelo', 'umbral', 'ts', 'latencia_ms'} <= set(x) for x in lineas)
    assert not any(c in x for x in lineas for c in COLUMNAS if c not in ('Amount',))
