"""Refresh Notebook 05 as the all-family region / cell-type characterization."""
from pathlib import Path
import nbformat as nbf


def build():
    cells = []
    def md(text):
        cells.append(nbf.v4.new_markdown_cell(text))
    def code(text):
        cells.append(nbf.v4.new_code_cell(text))

    md("""# 05 — All Rees motif families: regions and unique cell types

## tl;dr

This notebook characterizes **every connected Rees superpattern A–M**, including **A: convergent**, **B: chain**, and **C: divergent**, by region and by cell type with its region prefix removed. The current input contains **85 regional nodes, 69 distinct region-free names, and 18,572 connected induced triples**. Every one of the 69 names appears in the catalog and heatmaps; there is no top-20 truncation.

For example, CA1 Basket, CA2 Basket, CA3 Basket, and DG Basket contribute to **Basket**. **Basket CCK+, Horizontal Basket, and Wide Arbor Basket remain separate**, as do Axo Axonic and Horizontal Axo Axonic. The graph itself is not collapsed: two Pyramidal nodes from different regions can occur in the same triple and contribute two Pyramidal mentions.

The original E/I chain-signature analysis is retained at the end as a complementary embedded-path view. Its 28,037 directed chains are not the same counting unit as the 1,644 induced Rees B triples.

## Context & Methods

### Key assumptions

- **Induced families:** each unordered set of three distinct regional nodes is classified once using all six off-diagonal directed connections. Self-loops are excluded. A–M contain all connected triples. The full 16-class census also reports the three disconnected classes separately.
- **Cell-type grouping:** remove only the first anatomical-region token and normalize whitespace. Preserve the remaining name and all subtype/layer qualifiers. The complete mapping back to original nodes is exported; no biological synonym merging is inferred.
- **Region grouping:** keep the original nine prefixes, including CA3c, EC, LEC, and MEC separately, matching this notebook's earlier region analysis. Notebook 01's Figure 7 regional panel uses a different, explicitly merged regional scheme.
- **Member counts versus occurrence counts:** a triple has three node mentions. If it contains two regional Basket nodes, it contributes two Basket mentions but only one *distinct triple containing Basket*. Both measures are exported.
- **Percentages:** `mention_pct_within_family` divides by three times the family's triple count (each family column sums to 100%). `family_pct_within_group` divides by all mentions of that cell type or region across A–M (each group row sums to 100%). `occurrence_pct_containing_group` counts distinct triples and does not sum to 100% across groups.
- **Weights:** for all-family comparisons, an occurrence's weight is the sum of its nonzero off-diagonal absolute Mij weights. Each member receives that full weight when building makeup tables. Weight shares therefore divide by three times the family's total. These differ from the **product of the two edge magnitudes** used in the retained chain analysis.
- **Combinations:** a region-free type triple is an unordered multiset. Repeated type names are retained; composition alone does not specify which type occupies which directed role. Exact full-node identities and signed edges are retained in the occurrence export.
- **Interpretation:** these are descriptive frequencies and weight shares, not null-model enrichment, activity, or stability estimates. Groups represented by more regional nodes have more opportunities to participate.

## Data

### 1. Load the current graph and enumerate all families

Run from the project root with NumPy, pandas, Matplotlib, NetworkX, Pillow, and Jupyter installed. The notebook keeps its existing filename so links continue to work. New all-family outputs are under `outputs/ei_chain_signature_eda/all_families/`; original chain outputs retain their existing location.""")
    code("""from pathlib import Path
from math import comb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from IPython.display import display, Markdown

from motif_workflow import load_connectome
from motif_family_characterization import (
    FAMILIES, FAMILY_NAMES, characterize_families, heatmap_pages, export_tables,
)
from ei_chain_signature import ChainSignatureConfig, run_chain_signature_analysis

OUTPUT_DIR = Path('outputs/ei_chain_signature_eda/all_families')
TABLE_DIR, FIGURE_DIR = OUTPUT_DIR / 'tables', OUTPUT_DIR / 'figures'
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
pd.set_option('display.max_rows', 80)
pd.set_option('display.max_columns', None)
pd.set_option('display.max_colwidth', 100)
plt.rcParams.update({'font.size': 10, 'figure.dpi': 120,
                     'axes.spines.top': False, 'axes.spines.right': False})

data = load_connectome()
tables = characterize_families(data)
summary = tables['family_summary']
types = tables['cell_type_by_family']
regions = tables['region_by_family']
catalog = tables['unique_cell_type_catalog']
print(f"{len(data['labels'])} regional nodes -> {len(catalog)} distinct region-free cell-type names")
print(f"{len(tables['motif_occurrences']):,} connected induced triples across all {len(FAMILIES)} Rees families")""")
    md("""### 2. Verify counts and grouping denominators

The census is checked against both the existing export and an independent NetworkX census. Grouping by name must not change the number of graph nodes or triples, and each triple must contribute exactly three node mentions.""")
    code("""census = tables['rees_census_all_16'].set_index('triad_class')['count']
saved = pd.read_csv('outputs/consolidated_01_qc_census/triad_census.csv').set_index('triad_class')['count']
assert census.reindex(saved.index).equals(saved)
graph = nx.from_numpy_array(data['matrix'], create_using=nx.DiGraph)
graph.remove_edges_from(nx.selfloop_edges(graph))
assert census.to_dict() == nx.triadic_census(graph)
assert census.sum() == comb(len(data['labels']), 3)
assert tables['motif_occurrences'].motif_id.is_unique
assert len(tables['motif_members']) == 3 * summary.triple_count.sum()
for dimension, table in [('cell_type', types), ('region', regions)]:
    assert np.allclose(table.groupby('rees').node_mentions.sum(), 3 * summary.set_index('rees').triple_count)
    assert np.allclose(table.groupby('rees').mention_pct_within_family.sum(), 100)
    assert np.allclose(table.groupby('rees').weight_pct_within_family.sum(), 100)
    assert np.allclose(table.groupby(dimension).family_pct_within_group.sum(), 100)
    assert (table.distinct_triples <= table.node_mentions).all()
assert len(types) == len(catalog) * len(FAMILIES)
assert set(types.cell_type) == set(catalog.cell_type)
print('Passed: complete census, every cell type, three member credits per triple, and all share denominators.')""")
    md("""### 3. Complete unique-cell-type catalog

All region-free names are listed alphabetically. `regional_node_count` reports how many original graph nodes were grouped under the name. The exported catalog also includes every original full node label. A remaining phrase such as **CA1 Projecting Pyramidal** describes a projection target after the source prefix SUB is removed; it is retained as part of the cell-type name.""")
    code("""display(catalog[['cell_type', 'regional_node_count', 'regions', 'ei_labels']])
display(tables['node_catalog'].groupby('region').size().rename('regional_nodes').to_frame())""")
    md("""## Results

### 4. All 13 connected Rees families

Counts use one row per induced triple; edge-weight sums can count the same connection in multiple triples. The family letters follow the repository's Figure 7 mapping.""")
    code("""display(summary[['rees', 'dhl_class', 'family_name', 'triple_count',
                 'count_pct_connected', 'weight_pct_connected']].round(2))
fig, ax = plt.subplots(figsize=(11, 5))
ax.bar(summary.rees, summary.triple_count, color='#4b7899')
for i, count in enumerate(summary.triple_count):
    ax.text(i, count + 45, f'{count:,}', ha='center', fontsize=9)
ax.set(ylim=(0, summary.triple_count.max() * 1.16), xlabel='Rees superpattern',
       ylabel='Unique connected triples', title='Every connected Rees family, including convergent A and divergent C')
fig.tight_layout()
fig.savefig(FIGURE_DIR / 'all_family_counts.png', dpi=160, bbox_inches='tight')
plt.show()""")
    md("""### 5. Convergent and divergent patterns inside larger motifs

An induced M triangle is counted once as M, yet contains three convergent patterns, three divergent patterns, and six directed chains. The embedded counts below allow additional edges, so they overlap and must not be added to the induced census. The host-family table shows exactly where those patterns occur.""")
    code("""embedded = tables['embedded_two_edge_by_host']
counting_comparison = pd.DataFrame({
    'Rees template': ['A: convergent', 'B: chain', 'C: divergent'],
    'induced_triples': summary.set_index('rees').loc[['A', 'B', 'C'], 'triple_count'].to_numpy(),
    'embedded_occurrences': embedded[['A_convergent', 'B_chain', 'C_divergent']].sum().to_numpy(),
})
binary = data['matrix'] != 0
np.fill_diagonal(binary, False)
independent = [sum(comb(int(k), 2) for k in binary.sum(axis=0)),
    sum(int(binary[:, i].sum() * binary[i].sum() - (binary[:, i] & binary[i]).sum()) for i in range(len(binary))),
    sum(comb(int(k), 2) for k in binary.sum(axis=1))]
assert counting_comparison.embedded_occurrences.tolist() == independent
tables['induced_vs_embedded'] = counting_comparison
display(counting_comparison)
display(embedded)""")
    md("""### 6. Regional makeup of every family

The first heatmap asks **which regions supply the members of each family** (columns sum to 100%). The second asks **which families each region participates in** (rows sum to 100%). All nine original region labels are retained.""")
    code("""for metric, title, stem in [
    ('mention_pct_within_family', 'Region makeup within each Rees family (% of member slots)', 'region_makeup'),
    ('family_pct_within_group', 'Rees family profile within each region (% of member slots)', 'region_profiles')]:
    for page, fig in enumerate(heatmap_pages(regions, 'region', metric, title), 1):
        fig.savefig(FIGURE_DIR / f'{stem}_{page}.png', dpi=160, bbox_inches='tight')
        plt.show()
display(tables['region_scope_by_family'])""")
    md("""### 7. Every unique cell type across every Rees family

**All 69 names** appear in these alphabetically paginated heatmaps. Each row is a region-free cell type, and each row sums to 100% across A–M. Thus the colors compare a cell type's own family profile without letting common names overwhelm rarer names. Zero cells are blank; nonzero values below 1% have color but no numeral. Every value is preserved in the CSV.""")
    code("""type_figures = heatmap_pages(types, 'cell_type', 'family_pct_within_group',
    'Family profile of each region-free cell type (% of its member slots)', rows_per_page=23)
assert len(type_figures) == int(np.ceil(len(catalog) / 23))
for page, fig in enumerate(type_figures, 1):
    fig.savefig(FIGURE_DIR / f'all_cell_type_profiles_{page}.png', dpi=160, bbox_inches='tight')
    plt.show()""")
    md("""### 8. Cell-type makeup within each family

This reverses the denominator: each family column sums to 100% across cell types. All types are again shown, including infrequent ones. Both the raw counts and weight shares are available in `cell_type_by_family.csv`.""")
    code("""for page, fig in enumerate(heatmap_pages(types, 'cell_type', 'mention_pct_within_family',
    'Cell-type makeup within each Rees family (% of family member slots)', rows_per_page=23), 1):
    fig.savefig(FIGURE_DIR / f'all_cell_type_makeup_{page}.png', dpi=160, bbox_inches='tight')
    plt.show()""")
    md("""### 9. E/I composition and recurring type combinations

Every motif has an E/I composition even when it has no unique source–middle–target ordering. The composition table therefore uses 3E, 2E1I, 1E2I, and 3I for all families. The following region-free combinations are unordered multisets; repeated names are intentional. The preview shows three common combinations per family, while the export includes every combination.""")
    code("""display(tables['ei_composition_by_family'])
display(tables['cell_type_triples_by_family'].groupby('rees', sort=False).head(3)[
    ['rees', 'cell_type_triple', 'triple_count', 'count_pct_within_family']].round(2))
display(tables['region_triples_by_family'].groupby('rees', sort=False).head(2)[
    ['rees', 'region_triple', 'triple_count', 'count_pct_within_family']].round(2))""")
    md("""### 10. Inspect any unique cell type or family

Change `SELECTED_TYPE` to any exact name in the complete catalog, such as Axo Axonic, Basket, Bistratified, or Pyramidal. The first table covers all 13 families for that type. The second covers every cell type in `SELECTED_FAMILY` (A is convergent; C is divergent).""")
    code("""SELECTED_TYPE = 'Basket'
SELECTED_FAMILY = 'A'
assert SELECTED_TYPE in set(catalog.cell_type)
assert SELECTED_FAMILY in FAMILIES
display(catalog[catalog.cell_type == SELECTED_TYPE])
display(types[types.cell_type == SELECTED_TYPE][[
    'rees', 'node_mentions', 'distinct_triples', 'family_pct_within_group',
    'mention_pct_within_family', 'weight_pct_within_family', 'occurrence_pct_containing_group']].round(2))
display(types[types.rees == SELECTED_FAMILY].sort_values(['node_mentions', 'cell_type'], ascending=[False, True])[[
    'cell_type', 'node_mentions', 'distinct_triples', 'mention_pct_within_family',
    'weight_pct_within_family']].round(2))""")
    md("""### 11. Retained chain-signature analysis

The earlier eight-signature analysis remains available with its regional, region-free cell-type, source/middle/target-role, and pathway exports. This section counts **embedded simple directed chains**, even inside denser Rees families, and weights them by the **product** of the two edge magnitudes. It is a complementary view, not the all-family census.""")
    code("""chain_config = ChainSignatureConfig(
    data_path=Path('mij_netlist.csv'), output_dir=Path('outputs/ei_chain_signature_eda'),
    selected_signature='EII', top_n=20)
chains = run_chain_signature_analysis(chain_config, make_figures=False, show_figures=False)
display(chains.tables['signature_summary'].round(3))
display(chains.tables['cell_type_pathways_by_signature'].head(10))
print('Original region, cell-type, role, and pathway tables refreshed in', chain_config.table_dir)""")
    md("""### 12. Export the complete analysis

All cell types, families, regions, and combinations are exported, including zero entries in the full type-by-family and region-by-family grids. The input hashes and denominator definitions accompany the tables.""")
    code("""export_tables(tables, TABLE_DIR, [Path('mij_matrix.csv'), Path('mij_netlist.csv'),
    Path('rees_figure7.py'), Path('motif_family_characterization.py'), Path('motif_identities.py')])
print(f'{len(tables)} complete tables exported to {TABLE_DIR.resolve()}')
print(f'Figures saved to {FIGURE_DIR.resolve()}')""")
    md("""## Takeaways

Notebook 05 now covers **all connected families A–M and all unique region-free cell-type names**, rather than only chains or a top-20 subset. The figures expose both directions of the comparison: the families used by each cell type and the types that make up each family. Original regional identities remain recoverable in the catalog and motif-member table.

Keep the counting units separate: induced triples partition the connected three-node sets, while convergent/divergent/chain embeddings overlap. Likewise, member mentions can repeat a generic type within one triple; distinct-triple counts remove that repetition.""")
    code("""display(Markdown(f"**Verified coverage:** {len(catalog)} unique cell-type names × {len(FAMILIES)} connected Rees families "
    f"= {len(types):,} type–family rows, covering {summary.triple_count.sum():,} unique triples. "
    f"The graph retains all {len(data['labels'])} original regional nodes."))""")
    path = Path(__file__).parent / '05_ei_chain_signature_eda.ipynb'
    old = nbf.read(path, as_version=4)
    notebook = nbf.v4.new_notebook(cells=cells, metadata=old.metadata)
    notebook.metadata.kernelspec = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
    nbf.validate(notebook)
    nbf.write(notebook, path)
    print(path.name)


if __name__ == '__main__':
    build()
