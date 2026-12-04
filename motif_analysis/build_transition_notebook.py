"""Build the executable motif transition and MDS notebook."""
from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parent
notebook = nbf.v4.new_notebook()
cells = []


def md(source):
    cells.append(nbf.v4.new_markdown_cell(source))


def code(source):
    cells.append(nbf.v4.new_code_cell(source))


md("""# 06 — Three-neuron motif transitions and distance maps

## tl;dr

The complete ternary three-neuron catalog has **3,411 permutation classes**, each mapped to one of the **16 Rees directed superpatterns**. In this connectome, **399 classes occur across 98,770 induced triples**. The notebook calculates an 8 × 8 state transition matrix for every class, then compares the observed classes by permutation-minimized structural and dynamical distances. Across observed class pairs, structural and dynamical distances have Pearson **r = 0.769**. The two-dimensional MDS maps have normalized stress **0.328** and **0.309**, respectively, so their spacing is approximate.

## Context & methods

This combines two related but distinct frameworks:

- **Krauss et al. (2019)**: all 3 × 3 ternary weight matrices (−1, 0, +1), including self-connections; synchronous, bias-free Boltzmann updates; minimum Hamming distance between weight matrices and minimum Frobenius distance between transition matrices over neuron relabelings; classical MDS. [Paper](https://doi.org/10.3389/fncom.2019.00005).
- **Rees et al. (2016), Figure 7**: 16 directed, unweighted triad superpatterns, with self-connections excluded from the topology. [Paper](https://doi.org/10.1523/ENEURO.0205-16.2016). The letter-to-triad mapping comes from this repository's `rees_figure7.py`.

### Key assumptions

The input matrix is indexed `A[pre, post]`. Its nonzero signs are quantized to ±1 for the Krauss model; original magnitudes do not enter these transition matrices. In the default setting, diagonal entries are retained in the Krauss weight matrices, while Rees classification always ignores them. Each triple of cell types is counted once. This is a model-based comparison of local transition rules, not a measurement of biological activity or a reproduction of either paper's published numerical data.

The default distance run uses **all classes observed in this connectome**. Set `DISTANCE_SCOPE = "all"` to compare all 3,411 theoretical classes; that option has substantially higher time and memory cost. Enumeration and transition matrices always cover the full catalog.""")

md("""## Data

### 1. Load the connectome and set the comparison scope""")
code("""from pathlib import Path
from math import comb

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from motif_workflow import load_connectome
from motif_transition_mds import (
    STATES, classical_mds, enumerate_motifs, minimum_distances,
    observed_motif_counts, transition_matrices,
)
from rees_figure7 import REES_TO_DHL, calculate_figure7_tables

DISTANCE_SCOPE = "observed"  # "observed" or "all"
INCLUDE_SELF_LOOPS = True
OUTPUT_DIR = Path("outputs/motif_transition_mds")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 10, "figure.dpi": 120,
                     "axes.spines.top": False, "axes.spines.right": False})
data = load_connectome()
matrix = data["matrix"]
print(f"{len(data['labels'])} cell types; {comb(len(data['labels']), 3):,} induced triples")""")

md("""### 2. Enumerate ternary motifs and attach Rees labels

Two matrices belong to one Krauss class if a common permutation of their three neuron indices makes them identical. Rees labels use the nonzero **off-diagonal** pattern, ignoring signs and self-loops.""")
code("""catalog, representatives, code_to_class = enumerate_motifs()
observed_counts = observed_motif_counts(matrix, code_to_class, INCLUDE_SELF_LOOPS)
catalog["observed_triples"] = observed_counts
catalog["observed"] = catalog.observed_triples > 0

rees_check = calculate_figure7_tables(data)["census"].set_index("superpattern")["count"]
from_catalog = catalog.groupby("rees_superpattern").observed_triples.sum()
assert from_catalog.reindex(rees_check.index).equals(rees_check)
assert catalog.observed_triples.sum() == comb(len(data["labels"]), 3)

superpattern_counts = (catalog.groupby("rees_superpattern")
                       .agg(theoretical_classes=("motif_id", "size"),
                            observed_classes=("observed", "sum"),
                            observed_triples=("observed_triples", "sum"))
                       .reindex(REES_TO_DHL))
display(superpattern_counts)
print(f"{len(catalog):,} theoretical classes; {catalog.observed.sum():,} observed classes")""")

md("""### 3. Inspect the Rees composition of observed triples""")
code("""fig, ax = plt.subplots(figsize=(10, 4))
bars = ax.bar(superpattern_counts.index, superpattern_counts.observed_triples,
              color=["#9aa4ae" if label.startswith("-") else "#487a9c"
                     for label in superpattern_counts.index])
ax.set(title="Observed induced triples by Rees superpattern",
       xlabel="Rees superpattern (gray = disconnected)", ylabel="Triple count")
ax.grid(axis="y", alpha=.2)
fig.tight_layout()
plt.show()""")

md("""## Results

### 4. Calculate all state transition matrices

For current state `s` and next state `t`, each postsynaptic neuron fires independently with probability `sigmoid(sum_pre W[pre, post] × s[pre])`. Rows are current states and columns are next states, ordered `000` through `111`.""")
code("""all_transitions = transition_matrices(representatives)
assert all_transitions.shape == (3411, 8, 8)
assert np.allclose(all_transitions.sum(axis=2), 1.0, atol=1e-12)
np.savez_compressed(OUTPUT_DIR / "all_transition_matrices.npz",
                    motif_id=catalog.motif_id.to_numpy(),
                    krauss_name=catalog.krauss_name.to_numpy(),
                    weight_matrices=representatives,
                    transition_matrices=all_transitions,
                    states=STATES)

top_id = int(catalog.observed_triples.idxmax())
state_labels = ["".join(map(str, state)) for state in STATES]
print(f"Most frequent observed class: motif {top_id}, Krauss name "
      f"{catalog.loc[top_id, 'krauss_name']}, Rees {catalog.loc[top_id, 'rees_superpattern']}; "
      f"{catalog.loc[top_id, 'observed_triples']:,} triples")
display(pd.DataFrame(representatives[top_id], index=["pre 0", "pre 1", "pre 2"],
                     columns=["post 0", "post 1", "post 2"]))
display(pd.DataFrame(all_transitions[top_id], index=state_labels,
                     columns=state_labels).round(3))""")

md("""### 5. Compute permutation-minimized distances

Structural distance is the count of unequal ternary matrix entries. Dynamical distance is the Frobenius norm between two 8 × 8 transition matrices. For each pair, minimize over neuron relabelings. Six relative permutations suffice and give the same minimum as the paper's 36 ordered permutation pairs.""")
code("""if DISTANCE_SCOPE == "observed":
    selected_ids = np.flatnonzero(observed_counts)
elif DISTANCE_SCOPE == "all":
    selected_ids = catalog.motif_id.to_numpy()
else:
    raise ValueError("DISTANCE_SCOPE must be 'observed' or 'all'.")

selected = catalog.iloc[selected_ids].reset_index(drop=True)
structural_distance, dynamical_distance = minimum_distances(representatives[selected_ids])
assert np.array_equal(structural_distance, structural_distance.T)
assert np.allclose(dynamical_distance, dynamical_distance.T)
assert np.all(np.diag(structural_distance) == 0)
assert np.allclose(np.diag(dynamical_distance), 0)

np.savez_compressed(OUTPUT_DIR / f"{DISTANCE_SCOPE}_distance_matrices.npz",
                    motif_id=selected.motif_id.to_numpy(),
                    structural_hamming=structural_distance,
                    dynamical_frobenius=dynamical_distance)
pair_rows, pair_cols = np.triu_indices(len(selected), 1)
pair_correlation = np.corrcoef(structural_distance[pair_rows, pair_cols],
                               dynamical_distance[pair_rows, pair_cols])[0, 1]
print(f"Distance scope: {DISTANCE_SCOPE}; {len(selected):,} classes; "
      f"{len(pair_rows):,} distinct pairs; Pearson r = {pair_correlation:.3f}")""")

md("""### 6. Compare structural and dynamical distances""")
code("""rng = np.random.default_rng(7)
sample = rng.choice(len(pair_rows), size=min(12000, len(pair_rows)), replace=False)
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.scatter(structural_distance[pair_rows[sample], pair_cols[sample]],
           dynamical_distance[pair_rows[sample], pair_cols[sample]],
           s=8, alpha=.18, color="#3b6685", rasterized=True)
ax.set(title=f"Motif class distances: {DISTANCE_SCOPE} set (r = {pair_correlation:.2f})",
       xlabel="Minimum ternary Hamming distance (0–9 entries)",
       ylabel="Minimum transition-matrix Frobenius distance")
ax.grid(alpha=.2)
fig.tight_layout()
plt.show()""")

md("""### 7. Project each distance matrix with classical MDS

The coordinates are determined by double-centering squared distances and retaining the two largest positive eigenvalues. Axes have arbitrary orientation. Point size shows how often a class occurs; color shows the count of positive minus negative weights in its representative matrix. The largest observed classes appear in a lookup table below the maps. Negative eigenvalue mass and two-dimensional stress reveal how much geometry the map loses.""")
code("""structural_xy, structural_fit = classical_mds(structural_distance)
dynamical_xy, dynamical_fit = classical_mds(dynamical_distance)
embedding = selected[["motif_id", "krauss_name", "rees_superpattern",
                      "observed_triples", "positive_edges", "negative_edges"]].copy()
embedding["structural_x"], embedding["structural_y"] = structural_xy.T
embedding["dynamical_x"], embedding["dynamical_y"] = dynamical_xy.T
embedding["edge_balance"] = embedding.positive_edges - embedding.negative_edges
embedding.to_csv(OUTPUT_DIR / f"{DISTANCE_SCOPE}_mds_coordinates.csv", index=False)
catalog.to_csv(OUTPUT_DIR / "motif_catalog.csv", index=False)

fit = pd.DataFrame([structural_fit, dynamical_fit], index=["Structural", "Dynamical"])
display(fit.round(3))
print(f"Catalog and {DISTANCE_SCOPE} coordinates saved to {OUTPUT_DIR.resolve()}")""")

code("""sizes = 12 + 20 * np.log1p(embedding.observed_triples.to_numpy())
limits = max(1, int(np.abs(embedding.edge_balance).max()))
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), constrained_layout=True)
for ax, xy, title, fit_row in zip(
        axes, (structural_xy, dynamical_xy), ("Structural MDS", "Dynamical MDS"),
        (structural_fit, dynamical_fit)):
    marks = ax.scatter(xy[:, 0], xy[:, 1], c=embedding.edge_balance,
                       s=sizes, cmap="coolwarm", vmin=-limits, vmax=limits,
                       edgecolor="#20252b", linewidth=.2, alpha=.75)
    ax.set(title=f"{title} | stress {fit_row['normalized_stress_2d']:.2f}",
           xlabel="MDS dimension 1", ylabel="MDS dimension 2")
    ax.grid(alpha=.15)
fig.colorbar(marks, ax=axes, shrink=.8, label="Positive minus negative connections")
plt.show()
display(embedding.nlargest(10, "observed_triples")[["motif_id", "krauss_name",
    "rees_superpattern", "observed_triples", "edge_balance"]])""")

md("""## Takeaways

The catalog-to-Rees bridge preserves the repository's directed triad census exactly. Every full-catalog transition row sums to one, and the distance matrices are symmetric with zero diagonal. Structural and dynamical distances are positively associated across the **observed** classes (r = 0.769), but a given structural distance can correspond to a range of dynamical distances. The two-dimensional maps retain 28.4% of positive structural inertia and 54.8% of positive dynamical inertia; use the full distance matrices for quantitative comparisons. These are relationships under the specified Boltzmann model, not measured circuit activity.

### Rerun and extend

Run from the repository root with a Python environment containing NumPy, pandas, Matplotlib, NetworkX, and Jupyter. Outputs appear in `outputs/motif_transition_mds/`. For the theoretical full catalog distance analysis, change `DISTANCE_SCOPE` to `"all"` and rerun; expect much higher compute and memory use.""")

notebook.cells = cells
notebook.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
path = ROOT / "06_motif_state_transitions_and_mds.ipynb"
nbf.validate(notebook)
nbf.write(notebook, path)
print(path)
