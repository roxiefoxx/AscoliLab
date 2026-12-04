"""Cell-type identities of induced three-node motifs, using Rees Figure 7 letters.

Rows are unordered triples of distinct cell types. All six off-diagonal entries
determine topology; diagonal weights are retained only as audit metadata.
"""
from __future__ import annotations

from hashlib import sha256
from itertools import combinations, permutations
from pathlib import Path
import json
import textwrap

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from rees_figure7 import REES_TO_DHL, REGION_ALIASES
from weighted_motif_null import CODE2CLASS, PAIR_ORDER, TRIAD_CLASSES


KEY_LETTERS = ("M", "H", "E", "F", "D")
KEY_NAMES = {
    "M": "Fully reciprocal triangle",
    "H": "Common input into a reciprocal pair",
    "E": "Feed-forward triangle",
    "F": "Reciprocal pair with outgoing branch",
    "D": "Reciprocal pair with incoming branch",
}
# These role templates are isomorphic to the reference arrows in Figure 7A.
# H's pair and M's members are interchangeable; the displayed ordering is not
# a biological distinction. E/I label then full name breaks these symmetries.
ROLE_EDGES = {
    "M": tuple(PAIR_ORDER),
    "H": ((0, 1), (0, 2), (1, 2), (2, 1)),
    "E": ((0, 1), (0, 2), (1, 2)),
    "F": ((0, 1), (1, 0), (0, 2)),
    "D": ((0, 1), (1, 0), (2, 0)),
}
ROLE_NAMES = {
    "M": ("member 1", "member 2", "member 3"),
    "H": ("common source", "reciprocal member 1", "reciprocal member 2"),
    "E": ("source", "middle", "target"),
    "F": ("branching reciprocal member", "reciprocal partner", "branch target"),
    "D": ("input-receiving reciprocal member", "reciprocal partner", "external source"),
}
COLORED_PATTERNS = {
    "M:1E2I": {"rees": "M", "signature": "EII", "legacy": "300.2",
                 "wiring": "E <-> I1; E <-> I2; I1 <-> I2"},
    "F:E-I-I": {"rees": "F", "signature": "EII", "legacy": "111U.2",
                  "wiring": "E <-> I1; E -> I2"},
    "D:I-E-I": {"rees": "D", "signature": "IEI", "legacy": "111D.3",
                  "wiring": "I1 <-> E; I2 -> I1"},
    "F:E-I-E": {"rees": "F", "signature": "EIE", "legacy": "111U.6",
                  "wiring": "E1 <-> I; E1 -> E2"},
}
RANK_COLUMNS = ("edge_geomean_abs", "sum_abs_weight", "motif_id")


def role_order(block, labels, ei, letter):
    """Return an exact induced role match, including required absent edges."""
    template = np.zeros((3, 3), dtype=bool)
    for a, b in ROLE_EDGES[letter]:
        template[a, b] = True
    binary = np.asarray(block) != 0
    np.fill_diagonal(binary, False)
    matches = [p for p in permutations(range(3))
               if np.array_equal(binary[np.ix_(p, p)], template)]
    if not matches:
        raise ValueError(f"No induced role match for Rees {letter}")
    return min(matches, key=lambda p: tuple((ei[i], labels[i]) for i in p))


def enumerate_identities(data):
    """Return all connected occurrences and the complete 16-class census."""
    matrix = np.asarray(data["matrix"], dtype=float)
    labels, ei = list(data["labels"]), list(data["ei"])
    if matrix.shape != (len(labels), len(labels)) or not np.isfinite(matrix).all():
        raise ValueError("A finite square matrix matching the labels is required.")
    if len(set(labels)) != len(labels) or len(ei) != len(labels) or not set(ei) <= {"E", "I"}:
        raise ValueError("Unique cell names and one E/I label per cell are required.")
    reverse = {v: k for k, v in REES_TO_DHL.items()}
    census = dict.fromkeys(REES_TO_DHL, 0)
    rows = []
    for members in combinations(range(len(labels)), 3):
        block = matrix[np.ix_(members, members)].copy()
        diagonal = np.diag(block).copy()
        np.fill_diagonal(block, 0)
        bits = sum(int(block[a, b] != 0) << k for k, (a, b) in enumerate(PAIR_ORDER))
        dhl = TRIAD_CLASSES[int(CODE2CLASS[bits])]
        letter = reverse[dhl]
        census[letter] += 1
        if letter.startswith("-"):
            continue
        names = [labels[i] for i in members]
        colors = [ei[i] for i in members]
        absolute = np.abs(block[block != 0])
        regions = [REGION_ALIASES.get(n.split()[0], n.split()[0]) for n in names]
        fingerprint = json.dumps(sorted(names), ensure_ascii=False, separators=(",", ":"))
        row = {
            "motif_id": "triad_" + sha256(fingerprint.encode()).hexdigest()[:16],
            "rees": letter, "triad_class": dhl,
            "cell_types": " | ".join(names),
            "composition": f"{colors.count('E')}E{colors.count('I')}I",
            "region_scope": regions[0] if len(set(regions)) == 1 else "Interregional",
            "n_edges": len(absolute),
            "sum_abs_weight": float(absolute.sum()),
            "edge_geomean_abs": float(np.exp(np.log(absolute).mean())),
            "min_abs_edge": float(absolute.min()),
            "max_edge_share": float(absolute.max() / absolute.sum()),
            "signed_edges": "; ".join(
                f"{names[a]} -> {names[b]} ({'+' if block[a, b] > 0 else '-'})"
                for a, b in PAIR_ORDER if block[a, b] != 0),
        }
        for i in range(3):
            row[f"node_{i+1}"] = names[i]
            row[f"ei_{i+1}"] = colors[i]
            row[f"self_weight_{i+1}"] = diagonal[i]
        for a, b in PAIR_ORDER:
            row[f"w_{a+1}{b+1}"] = block[a, b]
        row.update({f"role_{i+1}": "" for i in range(3)})
        row.update({"role_ei": "", "role_description": "", "colored_pattern": "",
                    "legacy_pattern": ""})
        if letter in KEY_LETTERS:
            order = role_order(block, names, colors, letter)
            signature = "".join(colors[i] for i in order)
            row["role_ei"] = signature
            row["role_description"] = "; ".join(
                f"{role}: {names[i]}" for role, i in zip(ROLE_NAMES[letter], order))
            for slot, i in enumerate(order, 1):
                row[f"role_{slot}"] = names[i]
            for key, spec in COLORED_PATTERNS.items():
                if letter == spec["rees"] and signature == spec["signature"]:
                    row["colored_pattern"], row["legacy_pattern"] = key, spec["legacy"]
        rows.append(row)
    table = pd.DataFrame(rows)
    counts = pd.DataFrame([{"rees": k, "triad_class": REES_TO_DHL[k], "count": v}
                           for k, v in census.items()])
    return table, counts


def rank_occurrences(frame, sort_by="edge_geomean_abs"):
    if sort_by not in {"edge_geomean_abs", "sum_abs_weight"}:
        raise ValueError("Choose edge_geomean_abs or sum_abs_weight.")
    other = "sum_abs_weight" if sort_by == "edge_geomean_abs" else "edge_geomean_abs"
    return frame.sort_values([sort_by, other, "motif_id"], ascending=[False, False, True])


def find_motifs(frame, rees=None, contains=(), composition=None, colored_pattern=None,
                sort_by="edge_geomean_abs", top_n=10):
    """Filter by exact full cell names; preserve one row per unordered triple."""
    result = frame
    if rees is not None:
        if rees not in REES_TO_DHL:
            raise ValueError(f"Unknown Rees letter: {rees}")
        result = result[result.rees == rees]
    for name in ([contains] if isinstance(contains, str) else contains):
        result = result[result[["node_1", "node_2", "node_3"]].eq(name).any(axis=1)]
    if composition is not None:
        result = result[result.composition == composition]
    if colored_pattern is not None:
        if colored_pattern not in COLORED_PATTERNS:
            raise ValueError(f"Unknown colored pattern: {colored_pattern}")
        result = result[result.colored_pattern == colored_pattern]
    result = rank_occurrences(result, sort_by)
    return result if top_n is None else result.head(top_n)


def participant_summary(frame):
    """Counts include each member once; weight credits the entire triple."""
    long = pd.concat([
        frame[["motif_id", "rees", "triad_class", f"node_{i}", f"ei_{i}", "sum_abs_weight"]]
        .rename(columns={f"node_{i}": "cell_type", f"ei_{i}": "ei"})
        for i in range(1, 4)], ignore_index=True)
    result = long.groupby(["rees", "triad_class", "cell_type", "ei"], as_index=False).agg(
        occurrence_count=("motif_id", "size"), credited_abs_weight=("sum_abs_weight", "sum"))
    totals = frame.groupby("rees").size()
    result["fraction_of_family_occurrences"] = result.occurrence_count / result.rees.map(totals)
    return result.sort_values(["rees", "occurrence_count", "cell_type"], ascending=[True, False, True])


def join_enrichment(participants, path):
    """Attach existing node/class results, never occurrence-level p-values."""
    evidence = pd.read_csv(path)
    if evidence.duplicated(["cell_type", "triad_class"]).any():
        raise ValueError("Enrichment must have one row per cell type and triad class.")
    cols = ["cell_type", "triad_class", "observed_share", "null_mean_share", "z_score",
            "empirical_p_one_sided"]
    result = participants.merge(evidence[cols], on=["cell_type", "triad_class"],
                                how="left", validate="one_to_one")
    return result


def block_for_row(row, data):
    names = [row[f"node_{i}"] for i in range(1, 4)]
    indices = [data["labels"].index(name) for name in names]
    block = data["matrix"][np.ix_(indices, indices)].copy()
    np.fill_diagonal(block, 0)
    return names, block


def edge_table(row, data):
    names, block = block_for_row(row, data)
    return pd.DataFrame([{"source": names[a], "target": names[b],
                          "signed_weight": block[a, b], "abs_weight": abs(block[a, b])}
                         for a, b in PAIR_ORDER if block[a, b] != 0])


def draw_identity(row, data, title=None):
    """Show exact role-labeled wiring; equal widths avoid hiding weak edges."""
    names, block = block_for_row(row, data)
    letter = row["rees"]
    order = [names.index(row[f"role_{i}"]) for i in range(1, 4)]
    graph = nx.from_numpy_array(block, create_using=nx.DiGraph)
    positions = {order[0]: (0, 1), order[1]: (-1, -.55), order[2]: (1, -.55)}
    labels_ei = {n: data["ei"][data["labels"].index(names[n])] for n in range(3)}
    fig, ax = plt.subplots(figsize=(11, 6.2))
    for kind, shape, color in (("E", "o", "#d0873b"), ("I", "s", "#5384ad")):
        nodes = [n for n in graph if labels_ei[n] == kind]
        nx.draw_networkx_nodes(graph, positions, nodelist=nodes, node_shape=shape,
                               node_color=color, node_size=850, edgecolors="#25313c", ax=ax)
    nx.draw_networkx_labels(graph, positions, labels=labels_ei, font_weight="bold", ax=ax)
    for a, b in graph.edges:
        negative = block[a, b] < 0
        nx.draw_networkx_edges(graph, positions, edgelist=[(a, b)], ax=ax,
            node_size=1000, arrowsize=23, width=2,
            edge_color="#356a94" if negative else "#a76122",
            style="dashed" if negative else "solid",
            connectionstyle="arc3,rad=0.13" if block[b, a] != 0 else "arc3,rad=0")
    for slot, node in enumerate(order):
        x, y = positions[node]
        label = "\n".join(textwrap.wrap(names[node], width=30))
        role = ROLE_NAMES[letter][slot]
        ax.text(x, y + (.24 if slot == 0 else -.23), label + "\n" + role,
                ha="center", va="bottom" if slot == 0 else "top", fontsize=10.5)
    ax.set(xlim=(-2.05, 2.05), ylim=(-1.55, 1.95))
    ax.axis("off")
    ax.set_title(title or f"Rees {letter} | {KEY_NAMES[letter]}", fontsize=14, fontweight="bold", pad=8)
    fig.text(.5, .045, "E: circle / I: square    |    Positive edge: solid / negative edge: dashed\n"
             f"Geometric-mean edge magnitude: {row['edge_geomean_abs']:,.1f}    |    "
             f"Sum of edge magnitudes: {row['sum_abs_weight']:,.1f}", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .1, 1, 1))
    return fig


def export_identities(output_dir, data, occurrences, census, participants, top, colored,
                      anchors, source_paths):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tables = {"connected_motif_identities": occurrences, "rees_census": census,
              "cell_type_participation": participants, "top_key_motif_identities": top,
              "colored_candidate_identities": colored, "enriched_anchor_examples": anchors}
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    manifest = {
        "inputs": {str(p): sha256(Path(p).read_bytes()).hexdigest() for p in source_paths},
        "rees_to_dhl": REES_TO_DHL,
        "grain": "One unordered triple of three distinct cell types; induced off-diagonal topology",
        "key_letters": KEY_LETTERS,
        "n_types": len(data["labels"]), "connected_triples": len(occurrences),
        "all_triples": int(census['count'].sum()),
        "ranking": "Geometric mean or sum of absolute nonzero off-diagonal weights, within family",
        "caveat": "Node/class enrichment is not significance of an individual triple; no stability rerun.",
        "colored_patterns": COLORED_PATTERNS,
    }
    (out / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return tables
