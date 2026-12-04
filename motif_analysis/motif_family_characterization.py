"""Region and region-free cell-type characterization of every connected Rees family.

The underlying graph is never collapsed. Removing a region prefix groups node
participation after induced triples have been enumerated on the original graph.
"""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ei_chain_signature import parse_cell_type, parse_region
from motif_identities import enumerate_identities
from rees_figure7 import REES_TO_DHL


FAMILIES = list('ABCDEFGHIJKLM')
FAMILY_NAMES = {
    'A': 'Convergent', 'B': 'Chain', 'C': 'Divergent',
    'D': 'Reciprocal pair + incoming branch', 'E': 'Feed-forward triangle',
    'F': 'Reciprocal pair + outgoing branch', 'G': 'Directed cycle',
    'H': 'Common input into reciprocal pair', 'I': 'Two reciprocal pairs',
    'J': 'Reciprocal pair + cyclic path', 'K': 'Reciprocal pair with common target',
    'L': 'Five directed edges', 'M': 'Fully reciprocal triangle',
}


def node_catalog(data):
    return pd.DataFrame({
        'node': data['labels'], 'ei': data['ei'],
        'region': [parse_region(n) for n in data['labels']],
        'cell_type': [parse_cell_type(n) for n in data['labels']],
    })


def participation_table(members, nodes, dimension):
    """Complete group x family grid, including zeros; distinguish slots from triples."""
    categories = sorted(nodes[dimension].unique())
    grid = pd.MultiIndex.from_product([FAMILIES, categories], names=['rees', dimension])
    grouped = members.groupby(['rees', dimension]).agg(
        node_mentions=('motif_id', 'size'),
        distinct_triples=('motif_id', 'nunique'),
        credited_abs_weight=('sum_abs_weight', 'sum'))
    result = grouped.reindex(grid, fill_value=0).reset_index()
    family_slots = members.groupby('rees').size()
    family_counts = members.groupby('rees').motif_id.nunique()
    family_weight = members.groupby('rees').sum_abs_weight.sum()
    category_slots = members.groupby(dimension).size()
    category_weight = members.groupby(dimension).sum_abs_weight.sum()
    result['mention_pct_within_family'] = 100 * result.node_mentions / result.rees.map(family_slots)
    result['weight_pct_within_family'] = 100 * result.credited_abs_weight / result.rees.map(family_weight)
    result['family_pct_within_group'] = 100 * result.node_mentions / result[dimension].map(category_slots)
    result['family_weight_pct_within_group'] = 100 * result.credited_abs_weight / result[dimension].map(category_weight)
    result['occurrence_pct_containing_group'] = 100 * result.distinct_triples / result.rees.map(family_counts)
    return result


def composition_table(occurrences, members, dimension):
    """Unordered multiset of regions/types, retaining repeated region-free names."""
    combos = members.groupby('motif_id')[dimension].agg(lambda x: ' | '.join(sorted(x)))
    grouped = occurrences[['motif_id', 'rees', 'sum_abs_weight', 'edge_geomean_abs']].copy()
    grouped[dimension + '_triple'] = grouped.motif_id.map(combos)
    result = grouped.groupby(['rees', dimension + '_triple'], as_index=False).agg(
        triple_count=('motif_id', 'size'), sum_abs_weight=('sum_abs_weight', 'sum'),
        mean_edge_intensity=('edge_geomean_abs', 'mean'))
    result['count_pct_within_family'] = 100 * result.triple_count / result.groupby('rees').triple_count.transform('sum')
    return result.sort_values(['rees', 'triple_count', dimension + '_triple'], ascending=[True, False, True])


def embedded_counts(occurrences):
    """Count A/B/C embeddings within each unique induced host triple."""
    hosts = []
    for row in occurrences.itertuples(index=False):
        block = np.zeros((3, 3), dtype=bool)
        for a in range(3):
            for b in range(3):
                if a != b:
                    block[a, b] = getattr(row, f'w_{a+1}{b+1}') != 0
        incoming, outgoing = block.sum(axis=0), block.sum(axis=1)
        hosts.append({'host_rees': row.rees,
            'A_convergent': int((incoming == 2).sum()),
            'B_chain': int((incoming * outgoing).sum() - (block & block.T).sum()),
            'C_divergent': int((outgoing == 2).sum())})
    if not hosts:
        return pd.DataFrame(0, index=pd.Index(FAMILIES, name='host_rees'),
                            columns=['A_convergent', 'B_chain', 'C_divergent']).reset_index()
    return pd.DataFrame(hosts).groupby('host_rees').sum().reindex(FAMILIES, fill_value=0).reset_index()


def characterize_families(data):
    occurrences, census = enumerate_identities(data)
    nodes = node_catalog(data)
    # One row for each of the three regional nodes in each occurrence. A generic
    # cell name can legitimately occur twice or three times in a single triple.
    members = pd.concat([
        occurrences[['motif_id', 'rees', 'composition', 'sum_abs_weight', f'node_{slot}']]
        .rename(columns={f'node_{slot}': 'node'}).assign(member_slot=slot)
        for slot in (1, 2, 3)], ignore_index=True)
    members = members.merge(nodes, on='node', how='left', validate='many_to_one')
    if members[['cell_type', 'region', 'ei']].isna().any().any():
        raise ValueError('Every motif member must map to a known regional node.')
    catalog = nodes.groupby('cell_type', as_index=False).agg(
        regional_node_count=('node', 'size'),
        regions=('region', lambda s: ' | '.join(sorted(set(s)))),
        ei_labels=('ei', lambda s: ' | '.join(sorted(set(s)))),
        full_node_names=('node', lambda s: ' | '.join(sorted(s))))
    summary = occurrences.groupby('rees').agg(
        triple_count=('motif_id', 'size'), total_abs_weight=('sum_abs_weight', 'sum'),
        mean_edge_intensity=('edge_geomean_abs', 'mean')).reindex(FAMILIES)
    summary[['triple_count', 'total_abs_weight']] = summary[['triple_count', 'total_abs_weight']].fillna(0)
    summary['triple_count'] = summary.triple_count.astype(int)
    summary['count_pct_connected'] = 100 * summary.triple_count / len(occurrences)
    summary['weight_pct_connected'] = 100 * summary.total_abs_weight / summary.total_abs_weight.sum()
    summary['dhl_class'] = [REES_TO_DHL[s] for s in summary.index]
    summary['family_name'] = [FAMILY_NAMES[s] for s in summary.index]
    summary = summary.reset_index()
    compositions = pd.crosstab(occurrences.rees, occurrences.composition).reindex(
        index=FAMILIES, columns=['3E0I', '2E1I', '1E2I', '0E3I'], fill_value=0).reset_index()
    regional_scope = members.groupby('motif_id').region.nunique().rename('n_regions')
    scope = occurrences[['motif_id', 'rees']].merge(regional_scope, on='motif_id', validate='one_to_one')
    scope['scope'] = np.where(scope.n_regions == 1, 'Intraregional', 'Interregional')
    region_scope = pd.crosstab(scope.rees, scope.scope).reindex(
        index=FAMILIES, columns=['Intraregional', 'Interregional'], fill_value=0).reset_index()
    tables = {
        'rees_census_all_16': census, 'family_summary': summary,
        'node_catalog': nodes, 'unique_cell_type_catalog': catalog,
        'motif_occurrences': occurrences, 'motif_members': members,
        'cell_type_by_family': participation_table(members, nodes, 'cell_type'),
        'region_by_family': participation_table(members, nodes, 'region'),
        'cell_type_triples_by_family': composition_table(occurrences, members, 'cell_type'),
        'region_triples_by_family': composition_table(occurrences, members, 'region'),
        'ei_composition_by_family': compositions, 'region_scope_by_family': region_scope,
        'embedded_two_edge_by_host': embedded_counts(occurrences),
    }
    return tables


def heatmap_pages(table, dimension, metric, title, rows_per_page=24, order=None):
    """Complete coverage with one zero-based scale shared by every page."""
    pivot = table.pivot(index=dimension, columns='rees', values=metric).reindex(columns=FAMILIES)
    pivot = pivot.reindex(order if order is not None else sorted(pivot.index))
    finite_values = pivot.to_numpy()[np.isfinite(pivot.to_numpy())]
    maximum = float(finite_values.max()) if finite_values.size else 0.0
    # Use the maximum over ALL pages, not each page separately. A 0-100 scale
    # hides differences when 69 types each contribute only a few percent.
    color_max = max(5, 5 * np.ceil(maximum / 5))
    figures = []
    for start in range(0, len(pivot), rows_per_page):
        part = pivot.iloc[start:start + rows_per_page]
        fig, ax = plt.subplots(figsize=(13, max(4.5, .34 * len(part) + 1.9)))
        image = ax.imshow(part.to_numpy(), vmin=0, vmax=color_max, cmap='YlGnBu', aspect='auto')
        ax.set_xticks(range(len(FAMILIES)), FAMILIES)
        ax.set_yticks(range(len(part)), part.index, fontsize=9)
        ax.set_xlabel('Rees superpattern')
        ax.set_title(f'{title}\nRows {start+1}-{start+len(part)} of {len(pivot)}', pad=12)
        for y, values in enumerate(part.to_numpy()):
            for x, value in enumerate(values):
                if np.isfinite(value) and value >= 1:
                    ax.text(x, y, f'{value:.0f}', ha='center', va='center', fontsize=8,
                            color='white' if value >= color_max * .55 else '#20252b')
        fig.colorbar(image, ax=ax, label='Percent', shrink=.85)
        fig.tight_layout()
        figures.append(fig)
    return figures


def export_tables(tables, output_dir, sources):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / f'{name}.csv', index=False)
    manifest = {
        'input_sha256': {str(p): sha256(Path(p).read_bytes()).hexdigest() for p in sources},
        'grain': 'Unique unordered induced triples on the original region-specific graph',
        'cell_type_grouping': 'Remove only the first region token; preserve all subtype qualifiers',
        'region_grouping': 'Original prefixes; CA3c, EC, LEC, MEC remain separate',
        'rees_to_dhl': REES_TO_DHL,
        'regional_nodes': len(tables['node_catalog']),
        'unique_region_free_types': len(tables['unique_cell_type_catalog']),
        'connected_triples': len(tables['motif_occurrences']),
        'denominators': {
            'mention_pct_within_family': 'node mentions / (3 * family triple count)',
            'family_pct_within_group': 'group mentions in family / group mentions across A-M',
            'occurrence_pct_containing_group': 'distinct family triples containing group / family triple count',
            'weight_pct_within_family': 'full motif absolute weight credited per member / (3 * family total weight)',
        },
        'caveats': ['Grouping does not merge graph vertices or change the census.',
                    'Generic-type triples are unordered multisets, not new directed topology classes.',
                    'These are descriptive counts and weights, not enrichment or stability tests.'],
    }
    (out / 'analysis_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
