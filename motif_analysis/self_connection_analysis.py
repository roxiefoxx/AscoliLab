"""Within-type recurrence and paired diagonal-removal diagnostics.

All Rees labels ignore the diagonal. Global diagnostics use a discrete-time
linear operator with one intact-graph normalization per explicitly named lens.
"""
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json

import numpy as np
import pandas as pd

from ei_chain_signature import parse_cell_type, parse_region
from rees_figure7 import REES_TO_DHL
from weighted_motif_null import CODE2CLASS, PAIR_ORDER, TRIAD_CLASSES


def radius(matrix):
    return float(np.max(np.abs(np.linalg.eigvals(matrix))))


def transformed_matrix(matrix, lens):
    matrix = np.asarray(matrix, dtype=float)
    if lens == 'raw':
        return matrix.copy()
    if lens == 'signed_log1p':
        return np.sign(matrix) * np.log1p(np.abs(matrix))
    raise ValueError('lens must be raw or signed_log1p')


def normalized_operator(matrix, lens='raw', target=.95):
    """Return target-by-source operator and intact scale, with diagonal retained."""
    if not 0 < target < 1:
        raise ValueError('Choose a target strictly between zero and one.')
    transformed = transformed_matrix(matrix, lens)
    rho = radius(transformed)
    if rho <= 0:
        raise ValueError('A positive intact spectral radius is needed for this normalization.')
    scale = target / rho
    return transformed.T * scale, scale


def node_self_table(data):
    matrix = np.asarray(data['matrix'], dtype=float)
    diagonal = np.diag(matrix)
    absolute = np.abs(matrix)
    outgoing, incoming = absolute.sum(axis=1), absolute.sum(axis=0)
    result = pd.DataFrame({
        'node': data['labels'], 'ei': data['ei'],
        'region': [parse_region(n) for n in data['labels']],
        'cell_type': [parse_cell_type(n) for n in data['labels']],
        'self_weight': diagonal, 'abs_self_weight': np.abs(diagonal),
        'has_self': diagonal != 0,
        'self_sign': np.where(diagonal > 0, '+', np.where(diagonal < 0, '-', '0')),
        'out_abs_strength_including_self': outgoing,
        'in_abs_strength_including_self': incoming,
        'self_fraction_outgoing': np.divide(np.abs(diagonal), outgoing,
            out=np.full(len(outgoing), np.nan), where=outgoing != 0),
        'self_fraction_incoming': np.divide(np.abs(diagonal), incoming,
            out=np.full(len(incoming), np.nan), where=incoming != 0),
    })
    return result


def self_group_summary(nodes, group):
    rows = []
    for name, part in nodes.groupby(group, sort=True):
        present = part[part.has_self]
        rows.append({group: name, 'regional_nodes': len(part),
            'nodes_with_self': int(part.has_self.sum()),
            'positive_self': int((part.self_weight > 0).sum()),
            'negative_self': int((part.self_weight < 0).sum()),
            'self_prevalence_pct': 100 * part.has_self.mean(),
            'sum_abs_self_weight': part.abs_self_weight.sum(),
            'mean_abs_self_weight_all_nodes': part.abs_self_weight.mean(),
            'median_abs_self_weight_when_present': present.abs_self_weight.median(),
            'min_signed_self_weight': part.self_weight.min(),
            'max_signed_self_weight': part.self_weight.max(),
            'regions': ' | '.join(sorted(part.region.unique())),
            'full_node_names': ' | '.join(sorted(part.node)),
        })
    return pd.DataFrame(rows)


def all_triple_self_table(data, target=.95):
    """Every unordered triple, including disconnected triples; no twin expansion."""
    matrix = np.asarray(data['matrix'], dtype=float)
    labels = np.asarray(data['labels'])
    triples = np.array(list(combinations(range(len(labels)), 3)), dtype=int)
    if len(triples) == 0:
        raise ValueError('At least three nodes are needed.')
    blocks = matrix[triples[:, :, None], triples[:, None, :]]
    diagonals = np.diagonal(blocks, axis1=1, axis2=2).copy()
    offdiag = blocks.copy()
    offdiag[:, np.arange(3), np.arange(3)] = 0
    bits = np.zeros(len(triples), dtype=int)
    for k, (a, b) in enumerate(PAIR_ORDER):
        bits |= (offdiag[:, a, b] != 0).astype(int) << k
    classes = np.array(TRIAD_CLASSES)[CODE2CLASS[bits]]
    reverse = {v: k for k, v in REES_TO_DHL.items()}
    names = labels[triples]
    self_abs = np.abs(diagonals).sum(axis=1)
    between_abs = np.abs(offdiag).sum(axis=(1, 2))
    total_abs = self_abs + between_abs
    result = pd.DataFrame({
        'motif_id': ['triad_' + sha256(json.dumps(sorted(row), ensure_ascii=False,
            separators=(',', ':')).encode()).hexdigest()[:16] for row in names.tolist()],
        'rees': [reverse[c] for c in classes], 'triad_class': classes,
        'node_1': names[:, 0], 'node_2': names[:, 1], 'node_3': names[:, 2],
        'cell_types': [' | '.join(row) for row in names],
        'connected': ~np.isin(classes, ['003', '012', '102']),
        'n_self': (diagonals != 0).sum(axis=1),
        'n_positive_self': (diagonals > 0).sum(axis=1),
        'n_negative_self': (diagonals < 0).sum(axis=1),
        'self_signs_node_order': [''.join('+' if v > 0 else '-' if v < 0 else '0' for v in row) for row in diagonals],
        'self_weight_1': diagonals[:, 0], 'self_weight_2': diagonals[:, 1],
        'self_weight_3': diagonals[:, 2],
        'sum_abs_self': self_abs, 'sum_abs_between': between_abs,
        'self_weight_fraction': np.divide(self_abs, total_abs, out=np.full(len(total_abs), np.nan), where=total_abs != 0),
    })
    for lens in ('raw', 'signed_log1p'):
        _, scale = normalized_operator(matrix, lens, target)
        transformed = transformed_matrix(blocks, lens)
        without = transformed.copy()
        without[:, np.arange(3), np.arange(3)] = 0
        with_rho = np.abs(np.linalg.eigvals(transformed)).max(axis=1) * scale
        without_rho = np.abs(np.linalg.eigvals(without)).max(axis=1) * scale
        result[f'{lens}_local_rho_with_self'] = with_rho
        result[f'{lens}_local_rho_without_self'] = without_rho
        result[f'{lens}_local_delta_remove_self'] = without_rho - with_rho
    return result


def diagonal_ablation_sweep(data, target=.95):
    """Remove one node's diagonal in the full graph; retain every other entry."""
    rows = []
    for lens in ('raw', 'signed_log1p'):
        intact, scale = normalized_operator(data['matrix'], lens, target)
        baseline = radius(intact)
        for i, node in enumerate(data['labels']):
            ablated = intact.copy()
            ablated[i, i] = 0
            after = radius(ablated)
            rows.append({'lens': lens, 'node': node, 'ei': data['ei'][i],
                'region': parse_region(node), 'cell_type': parse_cell_type(node),
                'removed_self_weight_raw': data['matrix'][i, i],
                'removed_nonzero_edges': int(data['matrix'][i, i] != 0),
                'intact_scale': scale, 'baseline_rho': baseline, 'ablated_rho': after,
                'delta_rho': after - baseline, 'stable_discrete': bool(after < 1),
                'stability_margin': 1 - after})
    return pd.DataFrame(rows)


def exact_triple_interventions(data, nodes, target=.95):
    """Contrast internal-edge removal, diagonal removal, and full node silencing.

All operators retain their original dimension and intact normalization.
Silencing zeros the selected rows AND columns, including their diagonals.
"""
    if len(nodes) != 3 or len(set(nodes)) != 3:
        raise ValueError('Choose three distinct full regional node names.')
    indices = [data['labels'].index(n) for n in nodes]
    n = len(data['labels'])
    masks = {}
    internal = np.zeros((n, n), dtype=bool)
    internal[np.ix_(indices, indices)] = True
    np.fill_diagonal(internal, False)
    masks['remove_internal_between_type_edges'] = internal
    diagonal = np.zeros((n, n), dtype=bool)
    diagonal[indices, indices] = True
    masks['remove_selected_self_connections'] = diagonal
    masks['remove_internal_edges_and_self'] = internal | diagonal
    silence = np.zeros((n, n), dtype=bool)
    silence[indices, :] = True
    silence[:, indices] = True
    masks['silence_three_cell_types'] = silence
    records = []
    for lens in ('raw', 'signed_log1p'):
        intact, scale = normalized_operator(data['matrix'], lens, target)
        baseline = radius(intact)
        for action, mask in masks.items():
            ablated = intact.copy()
            ablated[mask] = 0
            after = radius(ablated)
            records.append({'lens': lens, 'intervention': action,
                'cell_types': ' | '.join(nodes),
                'removed_nonzero_edges': int(np.count_nonzero(intact[mask])),
                'intact_scale': scale, 'baseline_rho': baseline,
                'ablated_rho': after, 'delta_rho': after - baseline,
                'stable_discrete': bool(after < 1), 'stability_margin': 1 - after})
    return pd.DataFrame(records)


def export_self_tables(tables, output_dir, sources, target):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / f'{name}.csv', index=False)
    manifest = {
        'input_sha256': {str(p): sha256(Path(p).read_bytes()).hexdigest() for p in sources},
        'normalization_target': target,
        'operator': 'S = scale * transform(M).T; x(t+1) = S x(t)',
        'lenses': {'raw': 'M', 'signed_log1p': 'sign(M) * log(1 + abs(M))'},
        'scale': 'One scale per intact full graph and lens; held fixed for all removals',
        'population': '85 regional cell-type nodes; group names after removing only region prefix',
        'scope': 'All distinct-type triples receive LOCAL diagonal-removal comparison; single-node diagonal removals and selected-triple interventions use the FULL graph',
        'caveats': ['Within-type recurrence does not necessarily mean autapses.',
                    'Rees topology and connectedness ignore self-connections.',
                    'No exhaustive full-network three-node ablation sweep or null significance tests.',
                    'Local block spectra do not establish full-network stability effects.'],
    }
    (out / 'analysis_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
