"""Execute Notebook 08 and preserve its tables and figures."""
from execute_identity_notebook import execute_notebook


if __name__ == '__main__':
    execute_notebook('08_self_connection_characterization.ipynb',
                     'outputs/self_connection_characterization/notebook_preview.html')
