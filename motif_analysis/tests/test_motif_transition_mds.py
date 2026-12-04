"""Checks for the Rees/Krauss bridge and permutation-minimized distances."""
import unittest
from itertools import permutations

import numpy as np

from motif_transition_mds import (
    PERMUTATIONS, classical_mds, enumerate_motifs, minimum_distances,
    observed_motif_counts, transition_matrices,
)
from rees_figure7 import REES_TO_DHL


class MotifTransitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog, cls.matrices, cls.lookup = enumerate_motifs()

    def test_full_catalog_and_rees_mapping(self):
        self.assertEqual(len(self.catalog), 3411)
        self.assertEqual(self.catalog.orbit_size.sum(), 3**9)
        self.assertEqual(set(self.catalog.rees_superpattern), set(REES_TO_DHL))
        self.assertEqual(len(set(self.catalog.krauss_name)), 3411)

    def test_transition_rows_and_zero_motif(self):
        zero = np.zeros((3, 3), dtype=np.int8)
        transition = transition_matrices(np.stack([zero, self.matrices[10]]))
        np.testing.assert_allclose(transition.sum(axis=2), 1.0, atol=1e-12)
        np.testing.assert_allclose(transition[0], 1 / 8, atol=1e-12)

    def test_minimum_over_six_equals_full_36(self):
        matrices = self.matrices[[7, 33, 201]]
        structural, dynamical = minimum_distances(matrices)
        for i, j in ((0, 1), (0, 2), (1, 2)):
            a_variants = [matrices[i][np.ix_(p, p)] for p in PERMUTATIONS]
            b_variants = [matrices[j][np.ix_(p, p)] for p in PERMUTATIONS]
            hamming = min(np.count_nonzero(a != b) for a in a_variants for b in b_variants)
            a_transition = transition_matrices(np.stack(a_variants))
            b_transition = transition_matrices(np.stack(b_variants))
            frobenius = min(np.linalg.norm(a - b) for a in a_transition for b in b_transition)
            self.assertEqual(structural[i, j], hamming)
            self.assertAlmostEqual(dynamical[i, j], frobenius, places=12)

    def test_observed_counts_and_mds(self):
        graph = np.array([[0, 1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 0]])
        counts = observed_motif_counts(graph, self.lookup, include_self_loops=False)
        self.assertEqual(counts.sum(), 4)
        indices = np.flatnonzero(counts)
        d_struct, _ = minimum_distances(self.matrices[indices])
        coordinates, diagnostics = classical_mds(d_struct)
        self.assertEqual(coordinates.shape, (len(indices), 2))
        self.assertTrue(np.isfinite(coordinates).all())
        self.assertTrue(np.isfinite(list(diagnostics.values())).all())


if __name__ == "__main__":
    unittest.main()
