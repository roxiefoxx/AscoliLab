"""Execute Notebook 09 in-process and save an HTML reading preview."""
from execute_identity_notebook import execute_notebook


if __name__ == '__main__':
    execute_notebook('09_motif_outward_participation.ipynb',
                     'outputs/motif_outward_participation/notebook_preview.html')
