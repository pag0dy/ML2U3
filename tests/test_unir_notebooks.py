"""Pruebas de scripts/unir_notebooks.py. No requieren creditcard.csv."""

import importlib.util
from pathlib import Path

import nbformat

_ruta = Path(__file__).resolve().parent.parent / 'scripts' / 'unir_notebooks.py'
_spec = importlib.util.spec_from_file_location('unir_notebooks', _ruta)
unir_notebooks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(unir_notebooks)


def _notebook(ruta, titulo, codigo):
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_markdown_cell(f'# {titulo}\n\nTexto'), nbformat.v4.new_code_cell(codigo)]
    nb.cells[1].outputs = [nbformat.v4.new_output('stream', text='salida vieja')]
    nbformat.write(nb, ruta)


def test_listar_ordena_y_excluye(tmp_path):
    for nombre in ['04_b.ipynb', '02_a.ipynb', 'borrador.ipynb', '05_c.ipynb', 'final_codigoU3.ipynb']:
        _notebook(tmp_path / nombre, nombre, 'x = 1')
    rutas = unir_notebooks.listar_notebooks(tmp_path, excluir=['05_c.ipynb'], salida=tmp_path / '04_b.ipynb')
    assert [r.name for r in rutas] == ['02_a.ipynb']
    rutas = unir_notebooks.listar_notebooks(tmp_path)
    assert [r.name for r in rutas] == ['02_a.ipynb', '04_b.ipynb', '05_c.ipynb']


def test_unir_conserva_orden_y_quita_salidas(tmp_path):
    _notebook(tmp_path / '02_a.ipynb', 'Bloque 2', 'a = 2')
    _notebook(tmp_path / '04_b.ipynb', 'Bloque 4', 'b = 4')
    salida = tmp_path / 'unido.ipynb'
    unir_notebooks.unir(unir_notebooks.listar_notebooks(tmp_path, salida=salida), salida)
    nb = nbformat.read(salida, as_version=4)
    assert '1. Bloque 2' in nb.cells[0].source and '2. Bloque 4' in nb.cells[0].source
    assert 'lru_cache' in nb.cells[1].source
    codigo = [c.source for c in nb.cells if c.cell_type == 'code'][1:]
    assert codigo == ['a = 2', 'b = 4']
    assert all(not c.get('outputs') for c in nb.cells if c.cell_type == 'code')
    assert len({c.id for c in nb.cells}) == len(nb.cells)
