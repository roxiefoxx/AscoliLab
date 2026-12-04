"""Check exact induced topology and color roles, independently of graph ordering."""
from itertools import permutations
import unittest

import networkx as nx
import numpy as np

from motif_identities import enumerate_identities, KEY_LETTERS, find_motifs
from weighted_motif_null import PAIR_ORDER


def data_for(matrix, colors=('E', 'I', 'I'), names=('DG Source', 'CA1 Partner', 'CA1 Third')):
    return {'matrix': np.asarray(matrix, dtype=float), 'ei': np.array(colors), 'labels': list(names)}


class IdentityTests(unittest.TestCase):
    def test_every_binary_topology_independently(self):
        for code in range(64):
            matrix = np.zeros((3, 3))
            for k, (a, b) in enumerate(PAIR_ORDER):
                if code >> k & 1:
                    matrix[a, b] = 2 if a == 0 else -3
            np.fill_diagonal(matrix, 1000)
            identities, census = enumerate_identities(data_for(matrix))
            graph = nx.from_numpy_array(matrix, create_using=nx.DiGraph)
            graph.remove_edges_from(nx.selfloop_edges(graph))
            expected = nx.triad_type(graph)
            self.assertEqual(census.loc[census['count'] == 1, 'triad_class'].item(), expected)
            self.assertEqual(len(identities), int(nx.is_weakly_connected(graph)))
            if not identities.empty:
                row = identities.iloc[0]
                self.assertEqual(row.n_edges, graph.number_of_edges())
                self.assertEqual(row.sum_abs_weight, sum(abs(matrix[a, b]) for a, b in graph.edges))
                if row.rees in KEY_LETTERS:
                    self.assertEqual(set([row.role_1, row.role_2, row.role_3]), set(data_for(matrix)['labels']))

    def test_colored_roles_and_ids_invariant_under_all_permutations(self):
        cases = [
            ('F:E-I-I', [(0, 1), (1, 0), (0, 2)], ('E', 'I', 'I')),
            ('D:I-E-I', [(0, 1), (1, 0), (2, 0)], ('I', 'E', 'I')),
            ('M:1E2I', list(PAIR_ORDER), ('E', 'I', 'I')),
            ('F:E-I-E', [(0, 1), (1, 0), (0, 2)], ('E', 'I', 'E')),
        ]
        for pattern, edges, colors in cases:
            matrix = np.zeros((3, 3))
            for a, b in edges:
                matrix[a, b] = 2 if colors[a] == 'E' else -3
            base = data_for(matrix, colors)
            observed = []
            for p in permutations(range(3)):
                permuted = data_for(matrix[np.ix_(p, p)], [colors[i] for i in p], [base['labels'][i] for i in p])
                row = enumerate_identities(permuted)[0].iloc[0]
                self.assertEqual(row.colored_pattern, pattern)
                observed.append((row.motif_id, row.role_1, row.role_2, row.role_3))
            self.assertEqual(len(set(observed)), 1)

    def test_extra_edge_disqualifies_candidate_and_lookup_requires_both_names(self):
        matrix = np.array([[0, 2, 4], [-3, 0, -1], [0, 0, 0]])
        frame, _ = enumerate_identities(data_for(matrix))
        self.assertEqual(frame.iloc[0].colored_pattern, '')
        self.assertTrue(find_motifs(frame, colored_pattern='F:E-I-I').empty)
        self.assertEqual(len(find_motifs(frame, contains=['DG Source', 'CA1 Third'])), 1)
        self.assertTrue(find_motifs(frame, contains=['DG Source', 'Missing']).empty)


if __name__ == '__main__':
    unittest.main()
