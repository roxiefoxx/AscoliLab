"""Outward path participation for every three-cell-type motif.

One row represents an unordered triple of distinct cell types. All six
off-diagonal directed weights are retained for its induced Rees topology.
Self-connections are excluded from both the numerator and denominator.
"""
from __future__ import annotations

from hashlib import sha256
from math import comb
from pathlib import Path
import json

import numpy as np
import pandas as pd

from rees_figure7 import REES_TO_DHL
from weighted_motif_null import CODE2CLASS, PAIR_ORDER, TRIAD_CLASSES, TriadIndex


CLASS_TO_REES = {triad_class: letter for letter, triad_class in REES_TO_DHL.items()}


def enumerate_participation_ratios(data: dict) -> pd.DataFrame:
    """Score every triple's contribution to weighted two-step walks outward.

    The main numerator sums |W[i,k]| |W[k,j]| over i,k inside the triple and
    j outside. The denominator sums the same path products over all two-step
    directed walks in the 85-node network. This is a structural propagation
    proxy, not an observed or causal dynamical effect. A signed companion
    replaces absolute weights with W and retains path cancellation.

    Direct outward strength and the members' internal wiring share are
    included separately so the numerator and interpretation can be audited.
    """
    matrix = np.asarray(data["matrix"], dtype=float)
    labels = list(data["labels"])
    ei = np.asarray(data["ei"])
    n = len(labels)
    if matrix.shape != (n, n) or not np.isfinite(matrix).all():
        raise ValueError("A finite square matrix matching the labels is required.")
    if len(set(labels)) != n or len(ei) != n or not set(ei) <= {"E", "I"}:
        raise ValueError("Unique names and one E/I label per cell type are required.")

    triples = TriadIndex(n).abc
    if not len(triples):
        raise ValueError("At least three cell types are required.")
    absolute = np.abs(matrix).copy()
    np.fill_diagonal(absolute, 0.0)
    signed = matrix.copy()
    np.fill_diagonal(signed, 0.0)
    incoming_strength = absolute.sum(axis=0)
    outgoing_strength = absolute.sum(axis=1)
    strengths = incoming_strength + outgoing_strength
    blocks = absolute[triples[:, :, None], triples[:, None, :]]
    signed_blocks = signed[triples[:, :, None], triples[:, None, :]]
    internal_weight = blocks.sum(axis=(1, 2))
    member_internal = blocks.sum(axis=1) + blocks.sum(axis=2)
    member_strength = strengths[triples]
    member_strength_sum = member_strength.sum(axis=1)
    internal_share = np.divide(2 * internal_weight, member_strength_sum,
                               out=np.full(len(triples), np.nan),
                               where=member_strength_sum > 0)
    member_share = np.divide(member_internal, member_strength,
                             out=np.full(member_strength.shape, np.nan),
                             where=member_strength > 0)
    internal_incoming = blocks.sum(axis=1)
    external_outgoing = outgoing_strength[triples] - blocks.sum(axis=2)
    outward_path_weight = (internal_incoming * external_outgoing).sum(axis=1)
    total_two_step_weight = float(incoming_strength @ outgoing_strength)
    outward_ratio = np.divide(outward_path_weight, total_two_step_weight,
                              out=np.full(len(triples), np.nan),
                              where=total_two_step_weight > 0)
    direct_outward_weight = external_outgoing.sum(axis=1)
    total_edge_weight = float(outgoing_strength.sum())
    direct_outward_share = np.divide(direct_outward_weight, total_edge_weight,
                                     out=np.full(len(triples), np.nan),
                                     where=total_edge_weight > 0)

    signed_internal_incoming = signed_blocks.sum(axis=1)
    signed_external_outgoing = signed.sum(axis=1)[triples] - signed_blocks.sum(axis=2)
    signed_path_weight = (signed_internal_incoming * signed_external_outgoing).sum(axis=1)
    signed_path_ratio = np.divide(signed_path_weight, total_two_step_weight,
                                  out=np.full(len(triples), np.nan),
                                  where=total_two_step_weight > 0)
    for name, values in (("outward path ratio", outward_ratio),
                         ("direct outward share", direct_outward_share),
                         ("internal share", internal_share)):
        if np.any((values[np.isfinite(values)] < -1e-12) |
                  (values[np.isfinite(values)] > 1 + 1e-12)):
            raise AssertionError(f"{name} fell outside [0, 1].")
    if np.any(np.abs(signed_path_weight) > outward_path_weight + 1e-8):
        raise AssertionError("Signed path mass exceeds its absolute upper bound.")

    bits = np.zeros(len(triples), dtype=np.int64)
    for bit, (pre, post) in enumerate(PAIR_ORDER):
        bits |= (signed_blocks[:, pre, post] != 0).astype(np.int64) << bit
    triad_classes = np.asarray(TRIAD_CLASSES)[CODE2CLASS[bits]]
    rees = np.asarray([CLASS_TO_REES[triad_class] for triad_class in triad_classes])
    names = np.asarray(labels, dtype=object)[triples]
    colors = ei[triples]
    motif_ids = [
        "triad_" + sha256(json.dumps(sorted(row), ensure_ascii=False,
                                    separators=(",", ":")).encode()).hexdigest()[:16]
        for row in names
    ]
    table = pd.DataFrame({
        "motif_id": motif_ids,
        "rees": rees,
        "triad_class": triad_classes,
        "connected": ~pd.Series(rees).str.startswith("-").to_numpy(),
        "cell_types": [" | ".join(row) for row in names],
        "composition": [f"{int((row == 'E').sum())}E{int((row == 'I').sum())}I"
                        for row in colors],
        "n_edges": np.count_nonzero(blocks, axis=(1, 2)),
        "internal_abs_weight": internal_weight,
        "member_incident_abs_strength_sum": member_strength_sum,
        "internal_connection_share": internal_share,
        "outward_two_step_weight": outward_path_weight,
        "network_two_step_weight": total_two_step_weight,
        "outward_participation_ratio": outward_ratio,
        "signed_outward_two_step_weight": signed_path_weight,
        "signed_outward_ratio": signed_path_ratio,
        "direct_outward_abs_weight": direct_outward_weight,
        "direct_outward_share": direct_outward_share,
    })
    for position in range(3):
        slot = position + 1
        table[f"node_{slot}"] = names[:, position]
        table[f"ei_{slot}"] = colors[:, position]
        table[f"node_{slot}_incident_abs_strength"] = member_strength[:, position]
        table[f"node_{slot}_internal_share"] = member_share[:, position]
    if len(table) != comb(n, 3) or not table.motif_id.is_unique:
        raise AssertionError("Triple enumeration is incomplete or contains duplicate IDs.")
    return table


def rank_participation(table: pd.DataFrame) -> pd.DataFrame:
    """Add deterministic global and within-Rees outward-impact ranks."""
    required = {"motif_id", "rees", "connected", "outward_participation_ratio",
                "outward_two_step_weight"}
    if not required <= set(table):
        raise ValueError(f"Missing ranking columns: {sorted(required - set(table))}")
    ranked = table.sort_values(
        ["outward_participation_ratio", "outward_two_step_weight", "motif_id"],
        ascending=[False, False, True], na_position="last",
    ).reset_index(drop=True)
    ranked.insert(0, "global_rank", np.arange(1, len(ranked) + 1))
    connected_rank = pd.Series(pd.NA, index=ranked.index, dtype="Int64")
    connected_rank.loc[ranked.connected] = np.arange(1, int(ranked.connected.sum()) + 1)
    ranked.insert(1, "connected_rank", connected_rank)
    ranked.insert(2, "rank_within_rees", ranked.groupby("rees").cumcount() + 1)
    return ranked


def export_participation(output_dir: Path, ranked: pd.DataFrame) -> dict[str, Path]:
    """Save full unit-level results and the connected-only ranking."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "all": output_dir / "all_triple_outward_participation.csv",
        "connected": output_dir / "connected_triple_outward_ranking.csv",
    }
    ranked.to_csv(paths["all"], index=False)
    ranked.loc[ranked.connected].to_csv(paths["connected"], index=False)
    return paths
