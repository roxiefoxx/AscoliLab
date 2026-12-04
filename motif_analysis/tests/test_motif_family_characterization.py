"""Denominator and grouping checks for region-free motif characterization."""
import unittest

import numpy as np

from motif_family_characterization import characterize_families, FAMILIES


class FamilyCharacterizationTests(unittest.TestCase):
    def test_region_removal_keeps_repeated_type_slots_and_distinct_subtypes(self):
        data = {'labels': ['CA1 Basket', 'CA3 Basket', 'DG Basket CCK+', 'DG Axo Axonic'],
                'ei': np.array(['I'] * 4), 'matrix': -np.ones((4, 4))}
        result = characterize_families(data)
        self.assertEqual(set(result['unique_cell_type_catalog'].cell_type),
                         {'Basket', 'Basket CCK+', 'Axo Axonic'})
        self.assertEqual(len(result['motif_occurrences']), 4)
        self.assertEqual(len(result['cell_type_by_family']), 3 * len(FAMILIES))
        basket = result['cell_type_by_family'].query("rees == 'M' and cell_type == 'Basket'").iloc[0]
        self.assertEqual(basket.node_mentions, 6)
        self.assertEqual(basket.distinct_triples, 4)
        self.assertEqual(basket.mention_pct_within_family, 50)
        self.assertEqual(basket.occurrence_pct_containing_group, 100)
        combos = result['cell_type_triples_by_family'].cell_type_triple.tolist()
        self.assertIn('Basket | Basket | Basket CCK+', combos)
        self.assertEqual(result['region_by_family'].query("rees == 'M' and region == 'DG'").iloc[0].node_mentions, 6)

    def test_embedded_patterns_in_fully_reciprocal_triangle(self):
        data = {'labels': ['CA1 Pyramidal', 'CA3 Pyramidal', 'DG Basket'],
                'ei': np.array(['E', 'E', 'I']), 'matrix': np.ones((3, 3))}
        result = characterize_families(data)
        m = result['embedded_two_edge_by_host'].set_index('host_rees').loc['M']
        self.assertEqual(m.to_dict(), {'A_convergent': 3, 'B_chain': 6, 'C_divergent': 3})
        self.assertEqual(result['family_summary'].set_index('rees').loc['M', 'triple_count'], 1)
        # Absent families are zero count, with undefined percentages rather than invented zero shares.
        absent = result['cell_type_by_family'].query("rees == 'A'")
        self.assertTrue((absent.node_mentions == 0).all())
        self.assertTrue(absent.mention_pct_within_family.isna().all())


if __name__ == '__main__':
    unittest.main()
