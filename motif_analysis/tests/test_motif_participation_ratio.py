"""Validate unit-level outward path ratios and their denominators."""
import unittest

import numpy as np

from motif_participation_ratio import enumerate_participation_ratios, rank_participation


def small_data(matrix):
    return {
        "matrix": np.asarray(matrix, dtype=float),
        "labels": ["A", "B", "C", "D"][:len(matrix)],
        "ei": np.array(["E", "I", "E", "I"][:len(matrix)]),
    }


class OutwardParticipationTests(unittest.TestCase):
    def test_two_step_path_leaves_triple(self):
        # A -> B -> D is counted for unit A,B,C; A -> B is its internal step.
        matrix = np.zeros((4, 4))
        matrix[0, 1] = 2
        matrix[1, 3] = -3
        table = enumerate_participation_ratios(small_data(matrix))
        row = table.loc[table.cell_types == "A | B | C"].iloc[0]
        self.assertEqual(row.outward_two_step_weight, 6)
        self.assertEqual(row.network_two_step_weight, 6)
        self.assertEqual(row.outward_participation_ratio, 1)
        self.assertEqual(row.signed_outward_ratio, -1)
        self.assertEqual(row.direct_outward_share, 3 / 5)
        self.assertEqual(len(table), 4)
        self.assertEqual(len(set(table.motif_id)), 4)

    def test_self_connections_and_zero_denominators(self):
        matrix = np.diag([7, -9, 3, 11])
        table = enumerate_participation_ratios(small_data(matrix))
        self.assertTrue(table.outward_participation_ratio.isna().all())
        self.assertTrue(table.internal_connection_share.isna().all())
        self.assertTrue((table.n_edges == 0).all())

    def test_rank_and_permutation_invariance(self):
        matrix = np.zeros((4, 4))
        matrix[0, 1], matrix[1, 3], matrix[2, 3] = 2, -3, 5
        original = enumerate_participation_ratios(small_data(matrix))
        order = [2, 0, 3, 1]
        permuted = {
            "matrix": matrix[np.ix_(order, order)],
            "labels": [small_data(matrix)["labels"][i] for i in order],
            "ei": np.array([small_data(matrix)["ei"][i] for i in order]),
        }
        second = enumerate_participation_ratios(permuted)
        a = original.set_index("motif_id").outward_participation_ratio.sort_index()
        b = second.set_index("motif_id").outward_participation_ratio.sort_index()
        np.testing.assert_allclose(a, b)
        ranked = rank_participation(original)
        self.assertEqual(sorted(ranked.global_rank), list(range(1, 5)))
        self.assertTrue(ranked.outward_participation_ratio.is_monotonic_decreasing)


if __name__ == "__main__":
    unittest.main()
