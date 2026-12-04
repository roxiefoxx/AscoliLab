"""Direction-sensitive regression checks; run with unittest discover -s tests."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import schur_analysis_utils_script as schur
from schur_core_script import load_mij_data, load_source_receiver_matrix
from schur_signal_propagation_script import prepare_schur_model, propagate_signal
from schur_mode_greedy_trees_script import prepare_local_schur_model, load_schur_archive
import network_linear_systems_tools_script as linear
import inhibitory_schur_modulation_script as inhibitory


def local_module(path):
    name = 'orientation_' + '_'.join(path.relative_to(ROOT).with_suffix('').parts)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class OrientationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_mij_data(ROOT / 'matrices/mij_matrix.csv', ROOT / 'matrices/mij_netlist.csv')

    def test_every_netlist_edge_maps_pre_to_post(self):
        d = self.data
        expected = d.netlist.pivot(index='pre_neuron', columns='post_neuron', values='m_ij')
        expected = expected.reindex(index=d.labels, columns=d.labels).fillna(0)
        np.testing.assert_allclose(d.df_source_receiver, expected, rtol=1e-12, atol=1e-10)
        for pre in range(len(d.labels)):
            impulse = np.eye(len(d.labels))[:, pre]
            np.testing.assert_allclose(d.M @ impulse, expected.iloc[pre].to_numpy())

    def test_all_loaders_follow_an_asymmetric_chain(self):
        raw = np.array([[.2, 2., 0.], [0., .3, -3.], [0., 0., .4]])
        frame = pd.DataFrame(raw, index=['a', 'b', 'c'], columns=['a', 'b', 'c'])
        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp) / 'chain.csv'
            frame.to_csv(csv)
            candidates = [load_source_receiver_matrix(csv)[0],
                          load_mij_data(csv, None).M,
                          linear.load_source_receiver_csv(csv).M,
                          prepare_schur_model(csv, normalization='none').A,
                          prepare_local_schur_model(csv, normalization='none').A,
                          schur.prepare_left_action_schur(frame)['work_matrix']]
            for filename, function, attr in [
                ('schur_signal_propagation_script.py', 'prepare_schur_model', 'A'),
                ('schur_mode_greedy_trees_script.py', 'prepare_local_schur_model', 'A'),
                ('network_linear_systems_tools_script.py', 'load_source_receiver_csv', 'M'),
            ]:
                module = local_module(ROOT / 'archive' / filename)
                candidates.append(getattr(getattr(module, function)(csv, normalization='none'), attr))
            module = local_module(ROOT / 'archive/inhibitory_schur_modulation_script.py')
            candidates.append(module.load_mij_data(csv, None).M)
            for matrix in candidates:
                np.testing.assert_allclose(matrix, raw.T)
                np.testing.assert_allclose(matrix @ [1, 0, 0], [.2, 2, 0])
                self.assertAlmostEqual(np.linalg.matrix_power(matrix, 2)[2, 0], -6)

    def test_canonical_eigen_and_schur_residuals(self):
        comparison = schur.compare_left_action_self_conditions(self.data.df_source_receiver)
        for name, result in comparison['analyses'].items():
            M, Q, T = (result[k] for k in ['work_matrix', 'Q', 'T'])
            self.assertLess(np.linalg.norm(M - Q @ T @ Q.conj().T) / np.linalg.norm(M), 1e-12)
            np.testing.assert_allclose(np.tril(T, -1), 0, atol=1e-12)
            V, w = result['eigvecs'], result['eigvals']
            L, wl = result['eigvecs_left'], result['eigvals_left']
            np.testing.assert_allclose(M @ V, V * w, atol=1e-11)
            np.testing.assert_allclose(L.conj().T @ M, wl[:, None] * L.conj().T, atol=1e-11)
            if name == 'no_self':
                np.testing.assert_array_equal(np.diag(M), 0)

    def test_phase_changes_preserve_decomposition_in_every_helper(self):
        rng = np.random.default_rng(12)
        raw = rng.normal(size=(8, 8))
        helpers = [schur] + [local_module(p) for p in ROOT.rglob('schur_analysis_utils_script.py') if p.parent != ROOT]
        for module in helpers:
            for transpose in [False, True]:
                result = module.schur_decomp(raw, transpose=transpose)
                M, Q, T = (result[k] for k in ['work_matrix', 'Q', 'T'])
                np.testing.assert_allclose(Q @ T @ Q.conj().T, M, atol=1e-12)
                pivots = Q[np.argmax(abs(Q), axis=0), np.arange(len(Q))]
                np.testing.assert_allclose(pivots.imag, 0, atol=1e-12)
                self.assertTrue(np.all(pivots.real >= 0))

    def test_upper_triangle_sender_column_and_legacy_print(self):
        T = np.array([[.1, 2, 0], [0, .2, 3], [0, 0, .3]])
        np.testing.assert_allclose(T @ [0, 0, 1], [0, 3, .3])
        self.assertEqual(np.linalg.matrix_power(T, 2)[0, 2], 6)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            schur.print_unique_schur_modes([('Real', .3, np.eye(3)[:, 2], 2)], T, np.eye(3), ['a','b','c'])
        self.assertIn('Schur 3 -> Schur 2', output.getvalue())

    def test_heatmap_keeps_sender_columns_and_upper_triangle(self):
        T = np.array([[.1, 2, 1j], [0, .2, 3], [0, 0, .3]])
        with patch.object(plt, 'show'):
            ax = schur.plot_schur_t_heatmap(T)
        plotted = ax.collections[0].get_array().reshape(T.shape)
        self.assertEqual(plotted[1, 2], 3)
        self.assertTrue(np.ma.getmaskarray(plotted)[2, 1])
        self.assertIn('Sending', ax.get_xlabel())
        self.assertIn('Receiving', ax.get_ylabel())
        self.assertTrue(ax.yaxis_inverted())
        plt.close('all')

    def test_schur_propagation_matches_direct_cell_dynamics(self):
        model = prepare_schur_model(ROOT / 'matrices/mij_matrix.csv')
        for cell in [model.labels[0], model.labels[-1]]:
            result = propagate_signal(model, [cell], timesteps=5)
            x = result['initial_state']
            for observed in result['cell_states']:
                np.testing.assert_allclose(observed, x, atol=1e-11)
                x = model.A @ x

    def test_ei_blocks_and_path_labels(self):
        M = np.array([[0., -3.], [2., 0.]])
        ei = pd.Series(['e', 'i'], index=['E', 'I'])
        blocks = inhibitory.block_view(M, ei)
        np.testing.assert_array_equal(blocks['EI'], [[2.]])
        np.testing.assert_array_equal(blocks['IE'], [[-3.]])
        entries = linear.top_entries(M, ['E', 'I'], include_diagonal=False)
        row = entries.iloc[0]
        self.assertEqual((row.source, row.receiver, row.value), ('I', 'E', -3.))

    def test_saved_schur_archive_has_canonical_orientation(self):
        model = load_schur_archive(ROOT / 'outputs/schur_modes/schur_modes.npz')
        self.assertEqual(list(model.labels), self.data.labels)
        scale = .95 / max(abs(np.linalg.eigvals(self.data.M)))
        np.testing.assert_allclose(model.A, self.data.M * scale, atol=1e-12)
        np.testing.assert_allclose(model.Q @ model.T @ model.Q.conj().T, model.A, atol=1e-11)

    def test_individual_with_and_without_self_notebook_preparation(self):
        for path in ROOT.rglob('070826*.ipynb'):
            nb = json.loads(path.read_text(encoding='utf-8'))
            namespace = {}
            with contextlib.redirect_stdout(io.StringIO()):
                for cell in nb['cells']:
                    if cell['cell_type'] != 'code':
                        continue
                    source = ''.join(cell['source'])
                    if 'load_connectivity_matrix(csv_path)' in source or 'analysis = prepare_left_action_schur(' in source:
                        exec(compile(source, str(path), 'exec'), namespace)
            M = namespace['M']
            if 'noself' in path.name:
                np.testing.assert_array_equal(np.diag(M), 0)
            else:
                self.assertGreater(np.count_nonzero(np.diag(M)), 0)

    def test_72_cell_notebook_normalizes_transposed_operator(self):
        path = ROOT / 'individual_analyses/BINF751_finalproject_2.ipynb'
        nb = json.loads(path.read_text(encoding='utf-8'))
        cell = next(c for c in nb['cells'] if 'A = W_noself.astype(float).T.copy()' in ''.join(c.get('source', [])))
        W = pd.DataFrame([[0., 2.], [-3., 0.]], index=['E','I'], columns=['E','I'])
        ns = {'W_noself': W, 'display': lambda *args: None}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(''.join(cell['source']), ns)
        np.testing.assert_allclose(ns['J_spectral'], W.T * (.95 / np.sqrt(6)))

    def test_all_notebook_cells_parse_and_have_orientation_notes(self):
        notebooks = list(ROOT.rglob('*.ipynb'))
        self.assertTrue(notebooks)
        for path in notebooks:
            nb = json.loads(path.read_text(encoding='utf-8'))
            self.assertTrue(any('Orientation audit' in ''.join(c.get('source', [])) for c in nb['cells']))
            for i, cell in enumerate(nb['cells']):
                if cell['cell_type'] == 'code':
                    compile(''.join(cell['source']), f'{path}:cell{i}', 'exec')


if __name__ == '__main__':
    unittest.main()
