"""Build Notebook 08: within-type recurrence and explicit ablation scopes."""
from pathlib import Path
import nbformat as nbf


def build():
    cells = []
    def md(text):
        cells.append(nbf.v4.new_markdown_cell(text))
    def code(text):
        cells.append(nbf.v4.new_code_cell(text))

    md("""# 08 — Within-type self-connections and diagonal-removal sensitivity

## tl;dr

The current matrix has **71 self-connected regional cell-type nodes out of 85**: 27 excitatory and 44 inhibitory. This notebook characterizes their signs, magnitudes, and shares of incoming/outgoing coupling, then groups the results by **region** and all **69 region-free cell-type names**. Rees superpatterns retain their existing definitions.

Every one of the **98,770 unordered triples** is listed, including disconnected triples, with its diagonal weights and a paired **local 3×3** comparison with and without the diagonal. Among the **18,572 connected triples**, only **29** have no self-connections. Presence alone is therefore less informative than the self-connected member, sign, and weight.

The selected example **DG MOPP | DG Mossy | CA1 Pyramidal** has three nonzero diagonals and **no between-type edges** in the current matrix: it is disconnected **Rees −C**. A dedicated full-network comparison distinguishes removing those three diagonals, removing internal between-type edges, and silencing all three types.

## Context & Methods

### Key assumptions

- **Biological resolution:** the nodes represent cell types. A diagonal is within-type recurrence, not evidence of a single-neuron autapse. See the project's `paper_rees.txt` discussion of within-type connectivity and triad classification.
- **Rees family:** classify only the six off-diagonal entries. Self-connections decorate a triple without changing its A–M or disconnected −A/−B/−C family. Triples always contain three distinct original regional nodes; no twins or repeated instances are introduced.
- **Grouping:** strip only the first region token after computing node-level values. Preserve subtype qualifiers and original regional names. Grouping CA1 Basket with CA3 Basket does not turn an interregional edge into a diagonal.
- **Local descriptors:** retain each diagonal's signed weight and a sign string tied explicitly to `node_1`, `node_2`, `node_3`. These strings are not permutation-invariant motif classes. Self-weight fraction is `sum(abs(diagonal)) / sum(abs(all nine entries))`; an all-zero block has undefined fraction.
- **Dynamical model:** use the exploratory discrete-time linear map `x(t+1) = S x(t)`, with rows as targets and columns as sources. Each intact full-network operator is normalized to spectral radius **0.95**. That single factor is held fixed throughout all removals within its lens.
- **Two separate lenses:** raw Mij; and sign-preserving `sign(Mij) * log1p(abs(Mij))`. The latter is a sensitivity analysis that compresses the large weight range. It changes the model and is not a physical unit conversion. Each lens gets its own intact baseline scale.
- **Local versus global:** a local 3×3 spectral change does not measure the effect on the 85-node network. The single-diagonal sweep and selected-triple interventions explicitly recompute the full-network spectrum. Only those global results assess the selected whole-network model's stability.
- **Removal definitions:** internal-edge removal zeros only the six off-diagonal positions among the selected types; diagonal removal zeros only their three self-weights; silencing zeros their entire rows and columns, including connections to other types. The node set and normalization remain fixed.
- **Interpretation:** spectral radius below 1 denotes asymptotic stability of this discrete-time linear model; it does not establish biological stability or rule out transient amplification. No null-model significance or exhaustive full-network triple sweep is performed here.

## Data

### 1. Load the current matrix

Run from the project root. Dependencies are NumPy, pandas, Matplotlib, NetworkX, and Jupyter. Results are written to `outputs/self_connection_characterization/`.""")
    code("""from pathlib import Path
from math import comb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
from IPython.display import display, Markdown

from motif_workflow import load_connectome
from self_connection_analysis import (
    node_self_table, self_group_summary, all_triple_self_table,
    diagonal_ablation_sweep, exact_triple_interventions, export_self_tables,
    normalized_operator, radius,
)
from rees_figure7 import REES_TO_DHL

OUTPUT_DIR = Path('outputs/self_connection_characterization')
TABLE_DIR, FIGURE_DIR = OUTPUT_DIR / 'tables', OUTPUT_DIR / 'figures'
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
NORMALIZATION_TARGET = .95
SELECTED_NODES = ['DG MOPP', 'DG Mossy', 'CA1 Pyramidal']
pd.set_option('display.max_rows', 100)
pd.set_option('display.max_columns', None)
pd.set_option('display.max_colwidth', 100)
plt.rcParams.update({'font.size': 10, 'figure.dpi': 120,
                     'axes.spines.top': False, 'axes.spines.right': False})
data = load_connectome()
nodes = node_self_table(data)
region_summary = self_group_summary(nodes, 'region')
type_summary = self_group_summary(nodes, 'cell_type')
assert nodes.node.is_unique
assert ((nodes.self_weight > 0) <= nodes.ei.eq('E')).all()
assert ((nodes.self_weight < 0) <= nodes.ei.eq('I')).all()
print(f"{len(nodes)} regional nodes; {int(nodes.has_self.sum())} have nonzero diagonals; {len(type_summary)} region-free names")
display(pd.crosstab(nodes.ei, nodes.self_sign).reindex(columns=['+', '-', '0'], fill_value=0))""")
    md("""## Results

### 2. Complete node-level recurrence catalog

The two strength fractions use different denominators: all outgoing or all incoming absolute weights of that regional node, each including its diagonal once. A large fraction does not itself establish a large dynamical effect.""")
    code("""display(nodes[['node', 'ei', 'has_self', 'self_weight',
               'self_fraction_outgoing', 'self_fraction_incoming']].round(4))
display(Markdown('**Nodes without a stored self-connection:** ' + ', '.join(nodes.loc[~nodes.has_self, 'node'])))""")
    md("""### 3. Regional prevalence and magnitude

Presence is measured as a fraction of original regional nodes, not a fraction of motif appearances. EC, LEC, MEC, and CA3c retain their original region prefixes.""")
    code("""display(region_summary.drop(columns=['full_node_names']).round(3))
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.bar(region_summary.region, region_summary.self_prevalence_pct, color='#527ea6')
for i, row in enumerate(region_summary.itertuples(index=False)):
    ax.text(i, row.self_prevalence_pct + 2, f'{row.nodes_with_self}/{row.regional_nodes}', ha='center')
ax.set(ylim=(0, 115), xlabel='Original region', ylabel='Nodes with self-connection (%)',
       title='Within-type recurrence by region (labels: present / total nodes)')
fig.tight_layout(); fig.savefig(FIGURE_DIR / 'regional_self_prevalence.png', dpi=160, bbox_inches='tight')
plt.show()""")
    md("""### 4. All unique cell-type names, with regional differences retained

All 69 region-free names are included. Missing type–region combinations are gray; an existing node with a zero diagonal is labeled **0**. Plus/minus annotations denote the signed diagonal; the color bar uses a symmetric logarithmic scale with a linear interval around zero. Exact weights remain in the catalog.""")
    code("""display(type_summary[['cell_type', 'regional_nodes', 'nodes_with_self', 'self_prevalence_pct',
                      'positive_self', 'negative_self', 'min_signed_self_weight', 'max_signed_self_weight']].round(3))
pivot = nodes.pivot(index='cell_type', columns='region', values='self_weight').sort_index()
limit = max(1, float(np.abs(nodes.self_weight).max()))
cmap = plt.get_cmap('RdBu_r').copy(); cmap.set_bad('#dddddd')
for start in range(0, len(pivot), 23):
    part = pivot.iloc[start:start+23]
    fig, ax = plt.subplots(figsize=(13, 9.5))
    image = ax.imshow(part.to_numpy(), cmap=cmap,
        norm=SymLogNorm(linthresh=1, vmin=-limit, vmax=limit), aspect='auto')
    ax.set_xticks(range(len(part.columns)), part.columns)
    ax.set_yticks(range(len(part)), part.index, fontsize=9)
    for y, row in enumerate(part.to_numpy()):
        for x, value in enumerate(row):
            if np.isfinite(value):
                text = '+' if value > 0 else '-' if value < 0 else '0'
                normed = image.norm(value)
                ax.text(x, y, text, ha='center', va='center',
                        color='white' if normed < .2 or normed > .8 else '#20252b')
    ax.set(xlabel='Original region', title=f'Signed within-type weights | cell types {start+1}-{start+len(part)} of {len(pivot)}')
    fig.colorbar(image, ax=ax, label='Signed Mij diagonal (symmetric log scale)', shrink=.85)
    fig.tight_layout(); fig.savefig(FIGURE_DIR / f'self_weights_by_type_region_{start//23+1}.png', dpi=160, bbox_inches='tight')
    plt.show()""")
    md("""### 5. Enumerate every triple and preserve Rees identities

This export includes all combinations, not just connected motifs. Diagonal states are attached to the original member names. The two local spectral comparisons remove only the diagonal from the isolated 3×3 block and use the corresponding intact full-network scale.""")
    code("""triples = all_triple_self_table(data, NORMALIZATION_TARGET)
assert len(triples) == comb(len(nodes), 3)
assert triples.motif_id.is_unique
assert triples.n_self.sum() == int(nodes.has_self.sum()) * comb(len(nodes)-1, 2)
saved = pd.read_csv('outputs/consolidated_01_qc_census/triad_census.csv').set_index('triad_class')['count']
assert triples.groupby('triad_class').size().reindex(saved.index).equals(saved)
connected = triples[triples.connected]
print(f'{len(triples):,} total combinations; {len(connected):,} connected; {len(triples)-len(connected):,} disconnected')
display(pd.crosstab(triples.connected, triples.n_self).rename(index={False:'Disconnected', True:'Connected'}))
family_counts = pd.crosstab(triples.rees, triples.n_self).reindex(index=list(REES_TO_DHL), columns=[0,1,2,3], fill_value=0)
family_shares = family_counts.div(family_counts.sum(axis=1), axis=0) * 100
display(family_counts)
fig, ax = plt.subplots(figsize=(11, 5))
bottom = np.zeros(len(family_shares))
for count, color in zip([0,1,2,3], ['#dedede','#a6c8df','#4d8eb8','#1e4c75']):
    ax.bar(family_shares.index, family_shares[count], bottom=bottom, color=color, label=str(count))
    bottom += family_shares[count].to_numpy()
ax.set(xlabel='Rees superpattern (minus letters are disconnected)', ylabel='Triples within family (%)',
       title='Number of self-connected members per triple', ylim=(0,100))
ax.legend(title='Self-connected members', ncol=4, loc='upper center', bbox_to_anchor=(.5,1.23))
fig.tight_layout(); fig.savefig(FIGURE_DIR / 'self_count_by_rees.png', dpi=160, bbox_inches='tight')
plt.show()""")
    md("""### 6. Local diagonal-removal sensitivity across all connected families

These are changes in isolated-block spectral radius, **not** changes in full-network stability. Negative values mean that removing the diagonal lowers that block's radius; positive values mean it raises it. Both directions are possible in signed systems. The full export also contains the disconnected families.""")
    code("""fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
local_summaries = []
for ax, lens in zip(axes, ['raw', 'signed_log1p']):
    column = f'{lens}_local_delta_remove_self'
    samples = [connected.loc[connected.rees == letter, column].to_numpy() for letter in 'ABCDEFGHIJKLM']
    ax.boxplot(samples, tick_labels=list('ABCDEFGHIJKLM'), showfliers=False)
    ax.axhline(0, color='#555555', linewidth=.8)
    ax.set(title=f'{lens}: local 3x3 comparison', xlabel='Rees family', ylabel='Radius after diagonal removal minus before')
    grouped = triples.groupby('rees')[column].agg(['count','mean','median','min','max']).reindex(list(REES_TO_DHL))
    local_summaries.append(grouped.reset_index().assign(lens=lens))
fig.suptitle('Local self-connection sensitivity (outlier points omitted; all values exported)', fontsize=12)
fig.tight_layout(); fig.savefig(FIGURE_DIR / 'local_diagonal_sensitivity.png', dpi=160, bbox_inches='tight')
plt.show()
local_summary = pd.concat(local_summaries, ignore_index=True)
display(local_summary.round(6))""")
    md("""### 7. Full-network removal of each individual self-connection

Here each row removes one diagonal entry from the full 85-node operator, leaving all other connections unchanged. Nodes with no stored diagonal are included as zero-change controls. A positive delta means less stability margin under the selected discrete-time model. This is an exploratory perturbation sweep without significance testing.""")
    code("""single_ablation = diagonal_ablation_sweep(data, NORMALIZATION_TARGET)
assert np.allclose(single_ablation.baseline_rho, NORMALIZATION_TARGET)
assert np.allclose(single_ablation.loc[single_ablation.removed_nonzero_edges == 0, 'delta_rho'], 0)
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
for ax, lens in zip(axes, ['raw', 'signed_log1p']):
    ranked = single_ablation[single_ablation.lens == lens].copy()
    ranked['absolute_change'] = ranked.delta_rho.abs()
    top = ranked.nlargest(12, 'absolute_change').sort_values('delta_rho')
    ax.barh(top.node, top.delta_rho, color=['#b95e48' if d > 0 else '#4f85ab' for d in top.delta_rho])
    ax.axvline(0, color='#555555', linewidth=.8)
    ax.set(title=f'{lens}: 12 largest absolute changes', xlabel='Full-network spectral radius change')
fig.tight_layout(); fig.savefig(FIGURE_DIR / 'single_self_ablation.png', dpi=160, bbox_inches='tight')
plt.show()
display(single_ablation.assign(absolute_change=single_ablation.delta_rho.abs()).sort_values(
    ['lens','absolute_change'], ascending=[True,False]).groupby('lens').head(10).drop(columns='absolute_change').round(6))""")
    md("""### 8. Inspect an exact named triple and distinguish removal meanings

Change `SELECTED_NODES` in the setup cell to any three full regional node names. The default example is DG MOPP | DG Mossy | CA1 Pyramidal. Removing its internal off-diagonal edges is a no-op, while removing diagonals or silencing the cell types changes different parts of the network. The table below recomputes the **full-network** spectral radius for each intervention with the intact scale fixed.""")
    code("""selected = triples[triples[['node_1','node_2','node_3']].apply(lambda row: set(row) == set(SELECTED_NODES), axis=1)]
assert len(selected) == 1
indices = [data['labels'].index(name) for name in SELECTED_NODES]
display(pd.DataFrame(data['matrix'][np.ix_(indices, indices)], index=SELECTED_NODES, columns=SELECTED_NODES).round(6))
display(selected[['rees', 'triad_class', 'connected', 'n_self', 'self_weight_fraction',
    'raw_local_rho_with_self', 'raw_local_rho_without_self',
    'signed_log1p_local_rho_with_self', 'signed_log1p_local_rho_without_self']].round(6))
selected_ablation = exact_triple_interventions(data, SELECTED_NODES, NORMALIZATION_TARGET)
display(selected_ablation.drop(columns=['cell_types']).round(7))
display(Markdown('**Scope:** this is one selected triple under four interventions, not an exhaustive full-network sweep over all 98,770 triples.'))""")
    md("""### 9. Export and provenance

The complete triple table has all 98,770 combinations and both local diagonal-removal comparisons. The single-self ablation table covers every regional node in both lenses. Full-network triple interventions are saved only for the selected triple.""")
    code("""tables = {'node_self_connections': nodes, 'self_connections_by_region': region_summary,
    'self_connections_by_cell_type': type_summary, 'all_triple_self_connections': triples,
    'self_count_by_rees': family_counts.reset_index(), 'local_sensitivity_by_rees': local_summary,
    'single_diagonal_global_ablation': single_ablation, 'selected_triple_global_ablation': selected_ablation}
export_self_tables(tables, TABLE_DIR, [Path('mij_matrix.csv'), Path('mij_netlist.csv'),
    Path('rees_figure7.py'), Path('self_connection_analysis.py')], NORMALIZATION_TARGET)
print(f'Exported {len(tables)} tables and source hashes to {TABLE_DIR.resolve()}')""")
    md("""## Takeaways

Within-type recurrence is common, so inspect its **signed magnitude and regional identity**, not just presence. Rees family labels remain based on between-type wiring. The local and global sensitivity tables answer different questions and must be interpreted separately.

### Which notebook answers which ablation question?

| Notebook | Enumeration and removal scope |
|---|---|
| **07 — Motif cell-type identities** | All 18,572 connected distinct-type triples with exact names; no ablation. |
| **08 — This notebook** | All 98,770 distinct-type combinations; local diagonal removal for each; full-network removal of each individual diagonal and four interventions for a selected triple. |
| **03 — Motif dynamics and stability** | Loads Schur-ready occurrence exports and perturbs isolated 3×3 blocks. Existing canonical saved tables contain 2,000 occurrences; these are not a complete full-network triple-ablation sweep. |
| **triad_ablation_stability.ipynb** | Removes connections carrying entire E/I-colored pattern families, and removes pattern features for prediction. Its saved results predate the normalization update; required helper modules are absent from this folder. |

For the question **“What happens to whole-network stability if I silence each possible set of three cell types?”**, a separate exhaustive full-network node-ablation sweep is still needed. Removing the edges inside a motif, removing its diagonals, and silencing its cell types are distinct experiments. None of the existing saved analyses establishes the result for every triple under that last definition.""")
    notebook = nbf.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.11'},
    })
    nbf.validate(notebook)
    path = Path(__file__).parent / '08_self_connection_characterization.ipynb'
    nbf.write(notebook, path)
    print(path.name)


if __name__ == '__main__':
    build()
