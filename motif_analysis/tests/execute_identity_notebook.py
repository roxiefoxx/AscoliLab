"""Execute Notebook 07 in-process and render its saved HTML preview.

This uses the same IPython output capture as the existing Notebook 06 runner,
so no external Jupyter kernel or launcher is required on Windows.
"""
from base64 import b64encode
from io import BytesIO
from pathlib import Path
import sys
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nbformat
from nbconvert import HTMLExporter
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from traitlets.config import Config


def execute_notebook(notebook_name, preview_relative):
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    path = root / notebook_name
    notebook = nbformat.read(path, as_version=4)
    shell = InteractiveShell.instance(config=Config({'HistoryManager': {'hist_file': ':memory:'}}))
    warnings.filterwarnings('ignore', message='FigureCanvasAgg is non-interactive')
    count = 0
    for cell in notebook.cells:
        if cell.cell_type != 'code':
            continue
        count += 1
        print(f'Executing cell {count}', flush=True)
        before = set(plt.get_fignums())
        with capture_output() as captured:
            result = shell.run_cell(cell.source, store_history=True)
        error = result.error_before_exec or result.error_in_exec
        if error:
            raise RuntimeError(f'Cell {count} failed: {error}') from error
        cell.execution_count = count
        cell.outputs = []
        for name, content in (('stdout', captured.stdout), ('stderr', captured.stderr)):
            if content:
                cell.outputs.append(nbformat.v4.new_output('stream', name=name, text=content))
        for output in captured.outputs:
            cell.outputs.append(nbformat.v4.new_output('display_data', data=output.data, metadata=output.metadata))
        for number in sorted(set(plt.get_fignums()) - before):
            figure = plt.figure(number)
            buffer = BytesIO()
            figure.savefig(buffer, format='png', bbox_inches='tight', dpi=120)
            cell.outputs.append(nbformat.v4.new_output('display_data',
                data={'image/png': b64encode(buffer.getvalue()).decode('ascii')}, metadata={}))
            plt.close(figure)
    nbformat.validate(notebook)
    nbformat.write(notebook, path)
    exporter = HTMLExporter()
    exporter.exclude_input = True
    html, _ = exporter.from_notebook_node(notebook)
    preview = root / preview_relative
    preview.parent.mkdir(parents=True, exist_ok=True)
    preview.write_text(html, encoding='utf-8')
    print(f'Executed {count} cells; saved notebook and {preview.name}.', flush=True)


def main():
    execute_notebook('07_motif_cell_type_identities.ipynb', 'outputs/motif_identities/notebook_preview.html')


if __name__ == '__main__':
    main()
