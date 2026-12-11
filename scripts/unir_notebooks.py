"""Une los notebooks de cada bloque en el notebook único que pide la ficha (bloque 12).

Uso, desde la raíz del repositorio:

    python scripts/unir_notebooks.py                 # une notebooks/NN_*.ipynb en orden
    python scripts/unir_notebooks.py --ejecutar      # además lo ejecuta (hacerlo en Linux: WSL 2 o Colab)
    python scripts/unir_notebooks.py --excluir 00_reproduccion_u2.ipynb

Qué hace:

1. Toma `notebooks/NN_*.ipynb` (dos dígitos y guion bajo) en orden numérico y quita sus salidas.
2. Antepone una portada con los integrantes y un índice de bloques.
3. Agrega una celda que guarda en caché `cargar_datos()` y `cargar_artefactos()`, para que cada bloque
   siga llamándolas como en su notebook original sin volver a leer el CSV (144 MB, con verificación
   SHA-256) ni el modelo en cada bloque. `cargar_datos()` devuelve una copia, así ningún bloque altera
   los datos de los siguientes.
4. Escribe el resultado en `notebooks/` (para que `sys.path.append('..')` siga funcionando).

Cada notebook se ejecuta tal cual, en secuencia. Supuesto: un bloque solo usa variables que él mismo
define (si un bloque necesitara una variable de otro, debe leerla de `resultados/`, como el 05 hace
con el 04).
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

import nbformat

RAIZ = Path(__file__).resolve().parent.parent
CARPETA = RAIZ / 'notebooks'
SALIDA_POR_DEFECTO = CARPETA / 'bustos_chavez_godoy_orellana_codigoU3.ipynb'
PATRON = re.compile(r'^\d{2}_.+\.ipynb$')

PORTADA = """# Detección de fraude con tarjeta de crédito — Trabajo Unidad 3

**Machine Learning II · Universidad Mayor**

Integrantes: Hernán Bustos, Francisco Chávez, Paulina Godoy y Elías Orellana.

Este notebook reúne, en orden, los notebooks de cada bloque del repositorio. Se genera con
`python scripts/unir_notebooks.py --ejecutar` y debe ejecutarse en Linux (por ejemplo, WSL 2 o Google Colab),
porque el bloque 1 reconstruye el modelo de la U2 y solo se reproduce exactamente en ese sistema.

## Índice

{indice}
"""

CELDA_CACHE = """# Celda agregada por scripts/unir_notebooks.py: guarda en caché la carga de datos y de artefactos,
# para que cada bloque las llame como en su notebook original sin repetir la lectura.
import functools
import sys
sys.path.append('..')
import src.fraude as _fraude

_cargar_datos_original = _fraude.cargar_datos
_cargar_artefactos_original = _fraude.cargar_artefactos

@functools.lru_cache(maxsize=None)
def _datos_en_cache(verificar_hash=True, ruta=None):
    return _cargar_datos_original(verificar_hash=verificar_hash, ruta=ruta)

def _cargar_datos_cache(verificar_hash=True, ruta=None):
    return _datos_en_cache(verificar_hash, ruta).copy()   # copia: un bloque no altera a los siguientes

_fraude.cargar_datos = _cargar_datos_cache
_fraude.cargar_artefactos = functools.lru_cache(maxsize=None)(_cargar_artefactos_original)
print('Caché de cargar_datos() y cargar_artefactos() activo.')"""


def listar_notebooks(carpeta=CARPETA, excluir=(), salida=None):
    """Notebooks `NN_*.ipynb` de `carpeta`, en orden, sin los excluidos ni el archivo de salida."""
    excluir = set(excluir)
    rutas = sorted(r for r in carpeta.iterdir()
                   if PATRON.match(r.name) and r.name not in excluir
                   and (salida is None or r.resolve() != Path(salida).resolve()))
    if not rutas:
        raise FileNotFoundError(f'No hay notebooks NN_*.ipynb en {carpeta}.')
    return rutas


def titulo(nb, ruta):
    """Primer encabezado '# ...' del notebook, o el nombre del archivo si no tiene."""
    for celda in nb.cells:
        if celda.cell_type == 'markdown':
            for linea in celda.source.splitlines():
                if linea.startswith('# '):
                    return linea[2:].strip()
    return ruta.stem


def unir(rutas, salida):
    """Crea el notebook unido en `salida` a partir de `rutas` y devuelve el objeto nbformat."""
    notebooks = [(r, nbformat.read(r, as_version=4)) for r in rutas]
    indice = '\n'.join(f'{i}. {titulo(nb, r)} (`{r.name}`)' for i, (r, nb) in enumerate(notebooks, 1))
    unido = nbformat.v4.new_notebook()
    unido.metadata = notebooks[0][1].metadata
    unido.cells.append(nbformat.v4.new_markdown_cell(PORTADA.format(indice=indice)))
    unido.cells.append(nbformat.v4.new_code_cell(CELDA_CACHE))
    for ruta, nb in notebooks:
        unido.cells.append(nbformat.v4.new_markdown_cell(f'---\n\n*Origen: `notebooks/{ruta.name}`*'))
        for celda in nb.cells:
            nueva = (nbformat.v4.new_code_cell(celda.source) if celda.cell_type == 'code'
                     else nbformat.v4.new_markdown_cell(celda.source))
            unido.cells.append(nueva)   # celdas nuevas: sin salidas ni ids repetidos
    nbformat.validate(unido)
    nbformat.write(unido, salida)
    return unido


def ejecutar(salida, timeout=3600):
    """Ejecuta el notebook unido en su carpeta, guardando las salidas en el mismo archivo."""
    subprocess.run([sys.executable, '-m', 'jupyter', 'nbconvert', '--to', 'notebook', '--execute',
                    '--inplace', f'--ExecutePreprocessor.timeout={timeout}', Path(salida).name],
                   cwd=Path(salida).parent, check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--salida', type=Path, default=SALIDA_POR_DEFECTO)
    parser.add_argument('--excluir', nargs='*', default=[], help='nombres de notebooks a omitir')
    parser.add_argument('--ejecutar', action='store_true', help='ejecuta el notebook unido')
    parser.add_argument('--timeout', type=int, default=3600, help='segundos por celda al ejecutar')
    args = parser.parse_args(argv)
    args.salida = args.salida.resolve()

    rutas = listar_notebooks(excluir=args.excluir, salida=args.salida)
    unido = unir(rutas, args.salida)
    print(f'{args.salida.relative_to(RAIZ)}: {len(rutas)} notebooks, {len(unido.cells)} celdas')
    for r in rutas:
        print('  -', r.name)
    if args.ejecutar:
        ejecutar(args.salida, args.timeout)
        print('Ejecutado sin errores.')


if __name__ == '__main__':
    main()
