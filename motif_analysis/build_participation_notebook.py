"""Build Notebook 09: outward participation of every three-cell-type motif."""
from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parent
notebook = nbf.v4.new_notebook()
cells = []


def md(source):
    cells.append(nbf.v4.new_markdown_cell(source))


def code(source):
    cells.append(nbf.v4.new_code_cell(source))


md("""# 09 — Outward participation of every three-cell-type motif

## tl;dr

This notebook scores **all 98,770 unordered triples** from the **85 cell types**, including the 18,572 connected Rees motifs. The main ratio asks how much weighted two-step propagation from **inside a triple to the other 82 cell types** uses one of that triple's internal directed edges. The highest-ranked unit is **CA2 Pyramidal | CA3 Pyramidal | CA3c Pyramidal** (Rees M), accounting for **33.54%** of the network's absolute weighted two-step walk mass under this definition. That large share reflects the strong output of these cells as well as their internal wiring. It is a structural propagation proxy, **not a measured effect on activity or a causal ablation result**.

## Context & Methods

### Key assumptions

- **One motif unit** is one unordered set of three *distinct* cell types; each set is enumerated once. Rees classification uses all six off-diagonal directed entries, and disconnected triples remain in the full ranking.
- **Input orientation:** `mij_matrix.csv` uses `M[pre, post]`; `mij_netlist.csv` verifies orientation and E/I labels. Original absolute weight magnitudes are retained. Self-connections are excluded from this measure, matching Rees triad topology.
- **Main numerator:** for motif unit `T`, sum `|M[i,k]| × |M[k,j]|` over `i,k in T` and `j outside T`. The first step is internal to the motif; the second exits to the rest of the network.
- **Main denominator:** the same product summed over *all* directed two-step walks in the 85-cell-type network. `outward_participation_ratio = outward_two_step_weight / network_two_step_weight`. A zero denominator is reported as missing. Scores lie in [0, 1].
- **Companion measures:** `direct_outward_share` is the unit's direct outgoing absolute weight to the other 82 types divided by total network off-diagonal absolute weight. `signed_outward_ratio` retains edge signs and can cancel positive and negative paths. `internal_connection_share` describes how much of the three members' incident wiring lies within the unit; it is **not** the main outward ranking.
- **Interpretation:** removing the internal edges of `T` eliminates the counted outward two-step walks, but this calculation does not model compensation, longer paths, neural activity, or stability. Triple scores overlap and **must not be added** across motifs. High-output cells can dominate the ranking; no null-model enrichment claim is made.

The Rees labels use the mapping tested in `rees_figure7.py`. The stable `motif_id` matches the distinct-cell-type occurrence IDs in Notebook 07 for connected triples. The input and formula are recorded in the output manifest.""")

md("""## Data

### 1. Load the 85-cell-type connectome""")
code("""from pathlib import Path
from math import comb
from hashlib import sha256
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from motif_workflow import load_connectome
from motif_participation_ratio import (
    enumerate_participation_ratios, rank_participation, export_participation,
)
from rees_figure7 import REES_TO_DHL, calculate_figure7_tables

OUTPUT_DIR = Path('outputs/motif_outward_participation')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size': 10, 'figure.dpi': 120,
                     'axes.spines.top': False, 'axes.spines.right': False})

data = load_connectome()
assert len(data['labels']) == 85
print(f"{len(data['labels'])} cell types; {comb(len(data['labels']), 3):,} unordered triples")""")

md("""### 2. Enumerate, score, and reconcile every triple""")
code("""units = enumerate_participation_ratios(data)
ranked = rank_participation(units)
assert len(ranked) == comb(len(data['labels']), 3)
assert ranked.motif_id.is_unique
assert ranked.outward_participation_ratio.notna().all()
assert ranked.outward_participation_ratio.between(0, 1).all()

rees_census = calculate_figure7_tables(data)['census'].set_index('superpattern')['count']
unit_census = ranked.groupby('rees').size().reindex(rees_census.index)
assert unit_census.equals(rees_census)
assert ranked.connected.sum() == int(rees_census.loc[list('ABCDEFGHIJKLM')].sum())

# Reconcile IDs and topology with Notebook 07's existing connected-triple inventory.
identity_path = Path('outputs/motif_identities/connected_motif_identities.csv')
if identity_path.exists():
    identity = pd.read_csv(identity_path, usecols=['motif_id', 'rees']).set_index('motif_id')
    current = ranked.loc[ranked.connected, ['motif_id', 'rees']].set_index('motif_id')
    assert current.sort_index().equals(identity.sort_index())

absolute = np.abs(data['matrix']).copy()
np.fill_diagonal(absolute, 0)
network_two_step = float((absolute @ absolute).sum())
assert np.allclose(ranked.network_two_step_weight, network_two_step)
print(f"{len(ranked):,} triples; {ranked.connected.sum():,} connected; "
      f"{(ranked.outward_participation_ratio > 0).sum():,} with an outward two-step path")
print(f"Network absolute two-step walk weight: {network_two_step:,.3f}")""")

md("""## Results

### 3. Rank every three-cell-type unit by outward participation

The ratio is shown as a percentage of *all* network two-step walk weight. An occurrence with no internal directed edge has zero outward participation. The CSV retains exact ratios and all three member-level strengths.""")
code("""top_columns = ['global_rank', 'rees', 'cell_types', 'n_edges',
               'outward_two_step_weight', 'outward_participation_ratio',
               'signed_outward_ratio', 'direct_outward_share']
top = ranked.head(15)[top_columns].copy()
for column in ('outward_participation_ratio', 'signed_outward_ratio', 'direct_outward_share'):
    top[column] = (100 * top[column]).round(2)
display(top.rename(columns={
    'outward_participation_ratio': 'outward_ratio_percent',
    'signed_outward_ratio': 'signed_ratio_percent',
    'direct_outward_share': 'direct_output_percent',
}).round(2))

print('Top connected units by Rees family:')
leaders = ranked[ranked.connected & (ranked.rank_within_rees == 1)].copy()
leaders['outward_ratio_percent'] = 100 * leaders.outward_participation_ratio
display(leaders.sort_values('outward_participation_ratio', ascending=False)[
    ['rees', 'cell_types', 'outward_ratio_percent', 'n_edges']].round(3))""")

md("""### 4. Inspect the score distribution

The full ranking is highly skewed; the first panel uses a log scale for positive values and states the zero count separately. The second panel shows the top connected units with full cell names.""")
code("""positive = ranked.loc[ranked.outward_participation_ratio > 0,
                      'outward_participation_ratio']
zero_count = int((ranked.outward_participation_ratio == 0).sum())
fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5), constrained_layout=True)
axes[0].hist(100 * positive, bins=np.logspace(np.log10(100 * positive.min()),
              np.log10(100 * positive.max()), 60), color='#487a9c')
axes[0].set_xscale('log')
axes[0].set(title=f'Outward participation across all triples ({zero_count:,} zero)',
            xlabel='Share of network two-step walk weight (%)', ylabel='Triple count')
axes[0].grid(axis='y', alpha=.2)

connected_top = ranked[ranked.connected].head(10).iloc[::-1]
labels = [f"{row.rees}: {row.cell_types}" for row in connected_top.itertuples()]
axes[1].barh(labels, 100 * connected_top.outward_participation_ratio,
             color='#467b6d')
axes[1].set(title='Top connected three-cell-type units',
            xlabel='Share of network two-step walk weight (%)')
axes[1].grid(axis='x', alpha=.2)
plt.show()""")

md("""### 5. Check what drives the leading ratio

This direct calculation expands every `i → k → j` path from the leading unit to an outside cell type. It independently checks the vectorized numerator. Compare its direct outward share with its internal connection share to see why the ratio is more about network reach than internal concentration.""")
code("""leader = ranked.iloc[0]
members = [data['labels'].index(leader[f'node_{slot}']) for slot in (1, 2, 3)]
outside = [index for index in range(len(data['labels'])) if index not in members]
direct_sum = sum(absolute[i, k] * absolute[k, j]
                 for i in members for k in members for j in outside)
assert np.isclose(direct_sum, leader.outward_two_step_weight)
assert np.isclose(direct_sum / network_two_step, leader.outward_participation_ratio)
display(pd.DataFrame([{
    'motif': leader.cell_types,
    'Rees': leader.rees,
    'outward two-step share (%)': 100 * leader.outward_participation_ratio,
    'direct outward share (%)': 100 * leader.direct_outward_share,
    'internal connection share (%)': 100 * leader.internal_connection_share,
    'signed outward share (%)': 100 * leader.signed_outward_ratio,
}]).round(3))
print('The unit scores overlap; their sum is not a network partition.')""")

md("""### 6. Find a motif by cell types, Rees letter, or minimum ratio

Change the parameters below to inspect a subset. `CONTAINS` requires every listed full cell-type name; leave it empty to search all units. The full CSV remains the complete, unfiltered ranking.""")
code("""CONTAINS = []                    # e.g. ['DG Basket', 'CA3 Pyramidal']
REES = None                      # e.g. 'M'
CONNECTED_ONLY = True
MIN_RATIO = 0.0                 # fraction, not percent

matches = ranked.copy()
for cell_type in CONTAINS:
    matches = matches[matches[['node_1', 'node_2', 'node_3']].eq(cell_type).any(axis=1)]
if REES is not None:
    matches = matches[matches.rees == REES]
if CONNECTED_ONLY:
    matches = matches[matches.connected]
matches = matches[matches.outward_participation_ratio >= MIN_RATIO]
display(matches[['global_rank', 'rank_within_rees', 'rees', 'cell_types',
                 'outward_participation_ratio', 'signed_outward_ratio',
                 'direct_outward_share', 'n_edges']].head(15).round(6))
print(f"{len(matches):,} units match these filters")""")

md("""### 7. Save the complete ranked inventory and provenance""")
code("""exports = export_participation(OUTPUT_DIR, ranked)
sources = [Path('mij_matrix.csv'), Path('mij_netlist.csv'),
           Path('rees_figure7.py'), Path('motif_participation_ratio.py')]
manifest = {
    'source_sha256': {str(path): sha256(path.read_bytes()).hexdigest() for path in sources},
    'cell_types': len(data['labels']),
    'triple_count': len(ranked),
    'connected_count': int(ranked.connected.sum()),
    'network_two_step_abs_weight': network_two_step,
    'ratio_definition': 'sum_{i,k in T; j outside T} |M[i,k]| |M[k,j]| / sum_{i,k,j} |M[i,k]| |M[k,j]|',
    'matrix_orientation': 'M[pre, post]',
    'self_connections': 'excluded from numerator and denominator',
    'scores_additive_across_triples': False,
    'rees_to_dhl': REES_TO_DHL,
}
(OUTPUT_DIR / 'analysis_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
print(f"Saved {len(ranked):,} rows to {exports['all'].resolve()}")
print(f"Saved {ranked.connected.sum():,} connected rows to {exports['connected'].resolve()}")""")

md("""## Takeaways

The outward ratio ranks **potential two-step propagation from a three-cell-type unit to the other 82 types**, using the observed directed weight magnitudes. The top Rees M unit has an outward ratio of **33.54%**, while only about **1.04%** of its members' total incident absolute connection weight lies internally; strong network-facing connections explain much of its position. These high values nominate units for closer analysis. They do not establish a unique motif effect because units overlap and share hub cell types. A causal or dynamical effect would require a specified activity model or motif-edge perturbation against a suitable baseline.""")

notebook.cells = cells
notebook.metadata = {
    'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
    'language_info': {'name': 'python'},
}
path = ROOT / '09_motif_outward_participation.ipynb'
nbf.validate(notebook)
nbf.write(notebook, path)
print(path)
