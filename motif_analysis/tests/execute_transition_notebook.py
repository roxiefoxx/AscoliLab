"""Execute Notebook 06 in-process when a Jupyter kernel cannot launch.

Run from the project root. Exceptions stop execution, and rich outputs are
saved into the notebook so figures and tables are visible when opened.
"""
from pathlib import Path
import sys
from io import BytesIO
from base64 import b64encode
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from traitlets.config import Config


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    path = root / "06_motif_state_transitions_and_mds.ipynb"
    notebook = nbformat.read(path, as_version=4)
    shell = InteractiveShell.instance(config=Config({"HistoryManager": {"hist_file": ":memory:"}}))
    shell.user_ns["__name__"] = "__main__"
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
    number = 0
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        number += 1
        before = set(plt.get_fignums())
        with capture_output() as captured:
            result = shell.run_cell(cell.source, store_history=True)
        error = result.error_before_exec or result.error_in_exec
        if error:
            raise RuntimeError(f"Notebook cell {number} failed: {error}") from error
        cell.execution_count = number
        cell.outputs = []
        for name, content in (("stdout", captured.stdout), ("stderr", captured.stderr)):
            if content:
                cell.outputs.append(nbformat.v4.new_output("stream", name=name, text=content))
        for output in captured.outputs:
            cell.outputs.append(nbformat.v4.new_output("display_data", data=output.data,
                                                       metadata=output.metadata))
        for figure_number in sorted(set(plt.get_fignums()) - before):
            figure = plt.figure(figure_number)
            buffer = BytesIO()
            figure.savefig(buffer, format="png", bbox_inches="tight", dpi=120)
            cell.outputs.append(nbformat.v4.new_output(
                "display_data", data={"image/png": b64encode(buffer.getvalue()).decode("ascii")},
                metadata={}))
            plt.close(figure)
    nbformat.validate(notebook)
    nbformat.write(notebook, path)
    print(f"Executed {number} code cells and saved outputs to {path.name}.")


if __name__ == "__main__":
    main()
