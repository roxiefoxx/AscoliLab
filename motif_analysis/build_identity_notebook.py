"""Build Notebook 07; execute it separately to populate reviewed outputs."""
from pathlib import Path
import nbformat as nbf


def build():
    cells = []
    def md(text):
        cells.append(nbf.v4.new_markdown_cell(text))
    def code(text):
        cells.append(nbf.v4.new_code_cell(text))

    md("""# 07 — Cell-type identities of key Rees motifs

## tl;dr

This notebook identifies **which three cell types actually form each motif**, including their direction-specific roles, E/I labels, and signed edge weights. The focus is **Rees M, H, E, F, and D**, plus the colored variants previously highlighted by ablation or prediction. Each occurrence is one unordered triple of distinct cell types.

The first results table gives concrete examples, and the diagrams show their complete induced wiring. Rankings describe connection magnitudes; they do not establish that an individual triple is enriched or stabilizing. The last section provides exact-name lookup for any cell type or combination.

On the reviewed input, the leading geometric-mean example of **Rees H** is CA3c Pyramidal projecting to the reciprocal pair CA1 Basket / CA1 Basket CCK+. For **Rees E**, it is CA3c Pyramidal → CA1 Pyramidal → CA1 Perforant Path Associated QuadD, plus the direct source-to-target edge. Among the historical colored candidates, **Rees D:I-E-I** is instantiated by DG AIPRIM ↔ DG Granule with CA1 Back Projection → DG AIPRIM. The current distinct-type graph contains **210 M:1E2I, 971 F:E-I-I, 41 D:I-E-I, and 326 F:E-I-E** occurrences. These exact memberships are verified; their individual stability effects remain untested.

## Context & Methods

### Key assumptions

- **Rees letters:** use `REES_TO_DHL` from `rees_figure7.py`, the mapping independently tested against Figure 7A. In particular, **M = 300, H = 120D, E = 030T, F = 111U, D = 111D**. Some older pathway exports use a different lettering scheme; their letters and occurrence indices are not reused here.
- **Source and grain:** `mij_matrix.csv` is indexed `[presynaptic, postsynaptic]`; `mij_netlist.csv` supplies authoritative E/I labels. All six off-diagonal entries determine each induced motif. Self-connections do not affect its Rees class and are saved separately for audit.
- **Two descriptive rankings:** the default is the geometric mean of all nonzero edge magnitudes in a triple; a second view uses their sum. Both retain original Mij magnitudes. Compare rankings **within a superpattern**; neither is a measured activity, stability, or enrichment score. The largest-edge share shows when one connection dominates the sum.
- **Enrichment:** saved results in `outputs/consolidated_02_enrichment_chains/weighted_null/` test a *cell type's weighted class share*, using 100 null graphs. They do not test individual triples. Only the node/class evidence is labeled with z and p; it is never assigned to an occurrence.
- **Historical colored patterns:** exact wiring and E/I roles are matched anew on the current distinct-type graph. Legacy IDs are lookup labels only. The old ablation notebook used an unrolled graph that could include repeated-type twins and has an unexecuted normalization change; neither its counts nor its functional effects are copied onto these new occurrences.
- **Symmetry:** the two reciprocal members of H are interchangeable; all three members of M are structurally interchangeable. E/I label followed by full cell name breaks ties for display, not biological interpretation.
- **Regions:** CA3c is grouped into CA3 and LEC/MEC into EC only for the region-scope column. Original full cell names are always retained.

## Data

### 1. Load and verify the current inputs

Run from the project root with NumPy, pandas, Matplotlib, NetworkX, and Jupyter installed. All results below are computed from local inputs; no remote data or older Schur exports are required.""")
    code("""from pathlib import Path
from math import comb
import json

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from IPython.display import display, Markdown

from motif_workflow import load_connectome
from motif_identities import (
    KEY_LETTERS, KEY_NAMES, ROLE_NAMES, COLORED_PATTERNS, REES_TO_DHL,
    enumerate_identities, participant_summary, join_enrichment, rank_occurrences,
    find_motifs, draw_identity, edge_table, export_identities,
)

OUTPUT_DIR = Path('outputs/motif_identities')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TOP_N = 3
ENRICHMENT_PATH = Path('outputs/consolidated_02_enrichment_chains/weighted_null/weighted_triad_class_share_z.csv')
NULL_META_PATH = ENRICHMENT_PATH.with_name('weighted_motif_null_meta.json')
CENSUS_PATH = Path('outputs/consolidated_01_qc_census/triad_census.csv')
plt.rcParams.update({'font.size': 11, 'figure.dpi': 120,
                     'axes.spines.top': False, 'axes.spines.right': False})
pd.set_option('display.max_colwidth', 110)

data = load_connectome()
assert len(data['netlist']) == np.count_nonzero(data['matrix'])
assert not data['netlist'].duplicated(['pre_neuron', 'post_neuron']).any()
for i, kind in enumerate(data['ei']):
    nonzero = data['matrix'][i][data['matrix'][i] != 0]
    assert np.all(nonzero > 0) if kind == 'E' else np.all(nonzero < 0)
print(f"{len(data['labels'])} cell types; {comb(len(data['labels']), 3):,} unique triples")
null_meta = json.loads(NULL_META_PATH.read_text())
print(f"Saved enrichment: {null_meta['n_nulls']} null graphs; empirical p floor = {1/(null_meta['n_nulls']+1):.4f}")
print(null_meta['null_model'])""")
    md("""### 2. Rees identity key

The Rees letter is the primary label throughout; the standard directed triad code is retained for cross-reference.""")
    code("""identity_key = pd.DataFrame([
    {'Rees': letter, 'DHL class': REES_TO_DHL[letter], 'Topology': KEY_NAMES[letter],
     'Roles 1 / 2 / 3': ' / '.join(ROLE_NAMES[letter])}
    for letter in KEY_LETTERS
])
display(identity_key)
display(pd.DataFrame(REES_TO_DHL.items(), columns=['Rees', 'DHL class']).T)
identity_key.to_csv(OUTPUT_DIR / 'key_superpatterns.csv', index=False)""")
    md("""### 3. Enumerate exact triples and reconcile the census

The full export covers all connected Rees families A–M. Each occurrence gets a deterministic ID based on its three full cell names. Role columns are added for the five focus families.""")
    code("""occurrences, census = enumerate_identities(data)
assert census['count'].sum() == comb(len(data['labels']), 3)
assert occurrences.motif_id.is_unique
expected = pd.read_csv(CENSUS_PATH).set_index('triad_class')['count']
actual = census.set_index('triad_class')['count'].reindex(expected.index)
assert actual.equals(expected), 'Current inputs and saved census disagree.'
graph = nx.from_numpy_array(data['matrix'], create_using=nx.DiGraph)
graph.remove_edges_from(nx.selfloop_edges(graph))
assert actual.to_dict() == nx.triadic_census(graph)
participants = join_enrichment(participant_summary(occurrences), ENRICHMENT_PATH)
assert participants.occurrence_count.sum() == 3 * len(occurrences)
# Recompute the denominator over every triple, including disconnected classes,
# to ensure saved enrichment refers to these same observed weights.
weights = np.abs(data['matrix']).copy()
np.fill_diagonal(weights, 0)
strength = (weights + weights.T).sum(axis=1)
denominator = pd.Series((len(strength) - 3) * strength + weights.sum(), index=data['labels'])
recomputed_share = participants.credited_abs_weight / participants.cell_type.map(denominator)
assert np.allclose(recomputed_share, participants.observed_share, rtol=1e-9, atol=1e-12)
print(f"Verified {len(occurrences):,} connected triples against both the saved census and NetworkX.")
display(census[census.rees.isin(KEY_LETTERS)].set_index('rees').reindex(KEY_LETTERS))""")
    md("""## Results

### 4. Put cell names on the five key superpatterns

For each family, show the highest geometric-mean-weight occurrence first. This is one concrete, reproducible example—not the family's sole identity. The following sections expose alternative rankings and the strongest enriched-cell anchors.""")
    code("""top_parts = []
for letter in KEY_LETTERS:
    for metric in ('edge_geomean_abs', 'sum_abs_weight'):
        chosen = find_motifs(occurrences, rees=letter, sort_by=metric, top_n=TOP_N).copy()
        chosen['ranking'] = metric
        chosen['rank_within_family'] = range(1, len(chosen) + 1)
        top_parts.append(chosen)
top = pd.concat(top_parts, ignore_index=True)
representatives = top[(top.ranking == 'edge_geomean_abs') & (top.rank_within_family == 1)]
display(representatives[['rees', 'role_1', 'role_2', 'role_3', 'role_ei',
                         'edge_geomean_abs', 'sum_abs_weight', 'max_edge_share']].round(3))""")
    for letter in ("M", "H", "E", "F", "D"):
        md(f"### Rees {letter} — " + {
            "M": "Fully reciprocal triangle", "H": "Common input into a reciprocal pair",
            "E": "Feed-forward triangle", "F": "Reciprocal pair with outgoing branch",
            "D": "Reciprocal pair with incoming branch"}[letter])
        code(f"""selected = representatives[representatives.rees == '{letter}'].iloc[0]
figure = draw_identity(selected, data)
figure.savefig(OUTPUT_DIR / 'rees_{letter}_identity.png', dpi=160, bbox_inches='tight')
plt.show()
display(edge_table(selected, data).round(3))
alternatives = top[(top.rees == '{letter}') & (top.ranking == 'edge_geomean_abs')]
display(alternatives[['rank_within_family', 'role_1', 'role_2', 'role_3',
                      'role_ei', 'edge_geomean_abs', 'max_edge_share']].round(3))""")
    md("""### 5. Does the choice of weight ranking change the identity?

Geometric means reflect every present edge; sums can be dominated by one very large connection. The table compares the top identity under each definition. Neither ranking assigns statistical significance or functional importance.""")
    code("""rank_comparison = top[top.rank_within_family == 1][
    ['rees', 'ranking', 'cell_types', 'edge_geomean_abs', 'sum_abs_weight', 'max_edge_share']]
display(rank_comparison.round(3))
rank_comparison.to_csv(OUTPUT_DIR / 'ranking_comparison.csv', index=False)""")
    md("""### 6. Which cell types recur, and which are enriched?

These tables separate participation counts from saved weighted-class-share enrichment. A frequent member and a highly enriched member need not be the same cell type. For each family's most enriched member, the next table supplies three actual triples containing that cell. The anchor's z-score remains a node/class statistic.""")
    code("""for letter in KEY_LETTERS:
    display(Markdown(f'**Rees {letter} — recurring cell types**'))
    display(participants[participants.rees == letter].head(5)[
        ['cell_type', 'ei', 'occurrence_count', 'fraction_of_family_occurrences', 'z_score']].round(3))

anchors = []
for letter in KEY_LETTERS:
    eligible = participants[(participants.rees == letter) & participants.z_score.notna()]
    if eligible.empty:
        continue
    anchor = eligible.sort_values(['z_score', 'cell_type'], ascending=[False, True]).iloc[0]
    examples = find_motifs(occurrences, rees=letter, contains=anchor.cell_type, top_n=TOP_N).copy()
    examples['anchor_cell_type'] = anchor.cell_type
    examples['anchor_class_share_z'] = anchor.z_score
    examples['anchor_empirical_p_one_sided'] = anchor.empirical_p_one_sided
    examples['anchor_observed_class_share'] = anchor.observed_share
    examples['anchor_null_mean_class_share'] = anchor.null_mean_share
    anchors.append(examples)
anchor_examples = pd.concat(anchors, ignore_index=True)
display(anchor_examples[['rees', 'anchor_cell_type', 'anchor_class_share_z',
                         'role_1', 'role_2', 'role_3', 'edge_geomean_abs']].round(3))""")
    md("""### 7. Exact E/I-colored candidates from the earlier findings

Match the complete directed wiring, the absent edges, and the E/I label at each role. **Rees F:E-I-I** means an excitatory member reciprocally coupled to one inhibitory type and projecting to a second inhibitory type. **Rees D:I-E-I** means an inhibitory member reciprocally coupled to an excitatory type and receiving input from another inhibitory type.

Legacy IDs are shown only to connect these identities to the earlier notebook. Counts below are recomputed on the current distinct-cell-type graph. No stability or prediction effect has been measured for an individual occurrence here.""")
    code("""colored = occurrences[occurrences.colored_pattern != ''].copy()
colored_summary = pd.DataFrame([
    {'colored_identity': key, 'Rees': spec['rees'], 'legacy_id': spec['legacy'],
     'wiring': spec['wiring'], 'current_distinct_type_triples': int((colored.colored_pattern == key).sum())}
    for key, spec in COLORED_PATTERNS.items()
])
display(colored_summary)
colored_summary.to_csv(OUTPUT_DIR / 'colored_candidate_summary.csv', index=False)
for key, spec in COLORED_PATTERNS.items():
    examples = find_motifs(occurrences, colored_pattern=key, top_n=TOP_N)
    display(Markdown(f"**Rees {key}** — legacy `{spec['legacy']}`"))
    if examples.empty:
        display(Markdown('No occurrence on the current distinct-type graph.'))
        continue
    display(examples[['role_1', 'role_2', 'role_3', 'edge_geomean_abs', 'sum_abs_weight']].round(3))
    figure = draw_identity(examples.iloc[0], data, title=f"Rees {key} | {spec['wiring']}")
    figure.savefig(OUTPUT_DIR / f"colored_{spec['legacy']}.png", dpi=160, bbox_inches='tight')
    plt.show()""")
    md("""### 8. Look up a specific cell type, pair, or colored identity

Edit the parameters below. `CONTAINS` uses exact full names and requires every listed cell to occur in the triple; use an empty list to search the entire family. All six off-diagonal entries are used even if a three-node chain is present, so a chain embedded in a denser motif retains its denser Rees classification.""")
    code("""REES = 'M'
CONTAINS = ['DG Basket']
COMPOSITION = None          # e.g. '1E2I'
COLORED_PATTERN = None      # e.g. 'M:1E2I', 'F:E-I-I', 'D:I-E-I'
SORT_BY = 'edge_geomean_abs' # or 'sum_abs_weight'

matches = find_motifs(occurrences, rees=REES, contains=CONTAINS,
    composition=COMPOSITION, colored_pattern=COLORED_PATTERN, sort_by=SORT_BY, top_n=10)
display(matches[['motif_id', 'rees', 'cell_types', 'composition', 'role_description',
                 'edge_geomean_abs', 'sum_abs_weight']].round(3))
if not matches.empty:
    display(edge_table(matches.iloc[0], data).round(3))""")
    md("""### 9. Export complete identities and provenance

The main CSV contains all connected occurrences and their six directed weights. Smaller exports retain the key-family rankings, enriched-anchor examples, cell participation, and colored-pattern matches. IDs depend on the cell-name set; the input hashes identify the specific matrix version.""")
    code("""exports = export_identities(OUTPUT_DIR, data, occurrences, census, participants, top,
    colored, anchor_examples, [Path('mij_matrix.csv'), Path('mij_netlist.csv'),
        ENRICHMENT_PATH, NULL_META_PATH, CENSUS_PATH, Path('rees_figure7.py'),
        Path('motif_identities.py')])
print(f'Exported {len(exports)} tables and an input-hash manifest to {OUTPUT_DIR.resolve()}')""")
    md("""## Takeaways

The rows below state concrete identities computed in this run. Use the enriched-anchor table to trace node/class enrichment to its observed triples, and the role-specific colored table to nominate exact circuits for future perturbation. Those are different questions; neither warrants assigning the older family-level stability effect to a particular triple.""")
    code("""for row in representatives.itertuples(index=False):
    display(Markdown(f"- **Rees {row.rees}:** {row.role_1}; {row.role_2}; {row.role_3}. "
                     f"Role E/I = **{row.role_ei}**; highest geometric-mean edge magnitude within this family."))
display(Markdown(f"**Coverage:** {len(occurrences):,} connected triples; "
                 f"{len(colored):,} match the four explicit colored candidates. "
                 "All 16 class counts reconcile with the baseline census."))""")
    nb = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    })
    nbf.validate(nb)
    path = Path(__file__).parent / '07_motif_cell_type_identities.ipynb'
    nbf.write(nb, path)
    print(path.name)


if __name__ == '__main__':
    build()
