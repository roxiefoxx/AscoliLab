"""Check diagonal semantics, fixed scale, and distinct ablation masks."""
import unittest
import numpy as np

from self_connection_analysis import (all_triple_self_table, exact_triple_interventions,
    diagonal_ablation_sweep, normalized_operator, radius)


class SelfConnectionTests(unittest.TestCase):
    def test_diagonal_only_triple_is_disconnected_and_local_removal_is_zero(self):
        data = {'labels': ['DG A', 'CA1 B', 'CA3 C'], 'ei': np.array(['E','I','E']),
                'matrix': np.diag([2., -1., 3.])}
        row = all_triple_self_table(data).iloc[0]
        self.assertEqual(row.rees, '-C')
        self.assertFalse(row.connected)
        self.assertEqual(row.n_self, 3)
        self.assertEqual(row.self_weight_fraction, 1)
        self.assertAlmostEqual(row.raw_local_rho_with_self, .95)
        self.assertEqual(row.raw_local_rho_without_self, 0)
        actions = exact_triple_interventions(data, data['labels'])
        self.assertTrue(np.allclose(actions.query("intervention == 'remove_internal_between_type_edges'").delta_rho, 0))
        self.assertTrue(np.allclose(actions.query("intervention == 'remove_selected_self_connections'").ablated_rho, 0))

    def test_global_silencing_removes_external_edges_but_internal_ablation_does_not(self):
        matrix = np.diag([.2,.3,.4,.1])
        matrix[0,3] = 2
        matrix[3,0] = 2
        data = {'labels': ['DG A','DG B','CA1 C','CA3 D'], 'ei': np.array(['E']*4), 'matrix': matrix}
        result = exact_triple_interventions(data, data['labels'][:3]).query("lens == 'raw'").set_index('intervention')
        self.assertEqual(result.loc['remove_internal_between_type_edges', 'removed_nonzero_edges'], 0)
        self.assertEqual(result.loc['remove_selected_self_connections', 'removed_nonzero_edges'], 3)
        self.assertEqual(result.loc['silence_three_cell_types', 'removed_nonzero_edges'], 5)
        intact, scale = normalized_operator(matrix)
        self.assertAlmostEqual(result.loc['silence_three_cell_types', 'ablated_rho'], .1*scale)
        self.assertAlmostEqual(radius(intact), .95)
        self.assertTrue(np.allclose(result.intact_scale, scale))

    def test_zero_diagonal_is_noop_and_census_unchanged(self):
        matrix = np.array([[2.,1.,0.],[0.,0.,1.],[0.,0.,-1.]])
        data = {'labels': ['DG A','CA1 B','DG C'], 'ei': np.array(['E','E','I']), 'matrix': matrix}
        self.assertEqual(all_triple_self_table(data).iloc[0].rees, 'B')
        result = diagonal_ablation_sweep(data)
        self.assertTrue(np.allclose(result.query("node == 'CA1 B'").delta_rho, 0))


if __name__ == '__main__':
    unittest.main()
