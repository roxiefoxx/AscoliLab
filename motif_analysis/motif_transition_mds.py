"""Krauss-style three-neuron dynamics linked to Rees directed superpatterns.

Weight matrices use W[pre, post]. State transitions are synchronous,
independent Bernoulli updates with P(post=1) = sigmoid(W.T @ pre_state).
"""
from __future__ import annotations

from itertools import permutations
from math import comb

import numpy as np
import pandas as pd

from rees_figure7 import REES_TO_DHL
from weighted_motif_null import CODE2CLASS, PAIR_ORDER, TRIAD_CLASSES, TriadIndex


PERMUTATIONS = np.array(list(permutations(range(3))), dtype=np.int8)
POWERS = 3 ** np.arange(8, -1, -1, dtype=np.int64)
STATES = np.array(list(np.ndindex(2, 2, 2)), dtype=np.int8)
CLASS_TO_REES = {value: key for key, value in REES_TO_DHL.items()}


def _ternary_code(weights: np.ndarray) -> np.ndarray:
    """Base-three code for matrices with entries -1, 0, or 1."""
    values = np.asarray(weights)
    if values.shape[-2:] != (3, 3) or not np.isin(values, [-1, 0, 1]).all():
        raise ValueError("Expected (..., 3, 3) ternary weight matrices.")
    return np.matmul((values.reshape(-1, 9) + 1).astype(np.int64), POWERS)


def _decode_codes(codes: np.ndarray) -> np.ndarray:
    return ((codes[:, None] // POWERS) % 3 - 1).astype(np.int8).reshape(-1, 3, 3)


def _paper_name(weights: np.ndarray) -> int:
    return int(np.asarray(weights).reshape(9) @ POWERS)


def enumerate_motifs() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Enumerate the 3,411 permutation classes of all 3^9 ternary matrices.

    Returns catalog, representative matrices, and a code-to-catalog lookup.
    Representatives use the paper's minimum-absolute-name rule, with a
    deterministic signed tie break. The lookup is indexed by base-three code.
    """
    all_matrices = _decode_codes(np.arange(3**9))
    canonical_to_codes: dict[tuple[int, ...], list[int]] = {}
    for code, matrix in enumerate(all_matrices):
        key = min(tuple(matrix[np.ix_(perm, perm)].ravel()) for perm in PERMUTATIONS)
        canonical_to_codes.setdefault(key, []).append(code)

    rows = []
    representatives = []
    code_to_class = np.empty(3**9, dtype=np.int32)
    for class_index, codes in enumerate(canonical_to_codes.values()):
        names = [_paper_name(all_matrices[code]) for code in codes]
        chosen = min(range(len(codes)), key=lambda i: (abs(names[i]), names[i]))
        matrix = all_matrices[codes[chosen]]
        code_to_class[codes] = class_index
        bits = sum(int(matrix[pre, post] != 0) << bit
                   for bit, (pre, post) in enumerate(PAIR_ORDER))
        triad_class = TRIAD_CLASSES[CODE2CLASS[bits]]
        rows.append({
            "motif_id": class_index,
            "krauss_name": names[chosen],
            "rees_superpattern": CLASS_TO_REES[triad_class],
            "triad_class": triad_class,
            "offdiag_edges": int(np.count_nonzero(matrix) - np.count_nonzero(np.diag(matrix))),
            "self_loops": int(np.count_nonzero(np.diag(matrix))),
            "positive_edges": int((matrix > 0).sum()),
            "negative_edges": int((matrix < 0).sum()),
            "orbit_size": len(codes),
        })
        representatives.append(matrix)
    catalog = pd.DataFrame(rows)
    matrices = np.stack(representatives)
    assert len(catalog) == 3411 and set(catalog.rees_superpattern) == set(REES_TO_DHL)
    assert int(catalog.orbit_size.sum()) == 3**9
    return catalog, matrices, code_to_class


def observed_motif_counts(matrix: np.ndarray, code_to_class: np.ndarray,
                          include_self_loops: bool = True) -> np.ndarray:
    """Count each induced triple once after quantizing connection signs."""
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite square connectome matrix.")
    triples = TriadIndex(matrix.shape[0]).abc
    if len(triples) == 0:
        return np.zeros(int(code_to_class.max()) + 1, dtype=np.int64)
    weights = np.sign(matrix[triples[:, :, None], triples[:, None, :]]).astype(np.int8)
    if not include_self_loops:
        weights[:, range(3), range(3)] = 0
    ids = code_to_class[_ternary_code(weights)]
    counts = np.bincount(ids, minlength=int(code_to_class.max()) + 1)
    assert counts.sum() == comb(matrix.shape[0], 3)
    return counts


def transition_matrices(weights: np.ndarray) -> np.ndarray:
    """Return P[current state, next state] for each ternary motif."""
    weights = np.asarray(weights, dtype=float)
    if weights.ndim == 2:
        weights = weights[None]
    if weights.ndim != 3 or weights.shape[1:] != (3, 3):
        raise ValueError("Expected (motifs, 3, 3) weight matrices.")
    inputs = np.einsum("si,nij->nsj", STATES, weights)
    firing = 1.0 / (1.0 + np.exp(-inputs))
    transition = np.prod(np.where(STATES[None, None, :, :] == 1,
                                  firing[:, :, None, :],
                                  1.0 - firing[:, :, None, :]), axis=-1)
    if not np.allclose(transition.sum(axis=2), 1.0, atol=1e-12):
        raise AssertionError("Transition rows do not sum to one.")
    return transition


def minimum_distances(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Permutation-minimized Hamming and transition Frobenius distances.

    Comparing one canonical matrix to six permutations of the other is
    equivalent to the paper's minimum over all 36 permutation pairs, since a
    common neuron relabeling preserves both matrix norms.
    """
    weights = np.asarray(weights, dtype=np.int8)
    if weights.ndim != 3 or weights.shape[1:] != (3, 3):
        raise ValueError("Expected (motifs, 3, 3) weight matrices.")
    variants = np.stack([weights[:, perm][:, :, perm] for perm in PERMUTATIONS], axis=1)
    transitions = transition_matrices(variants.reshape(-1, 3, 3)).reshape(len(weights), 6, 8, 8)
    n = len(weights)
    structural = np.zeros((n, n), dtype=np.uint8)
    dynamical = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        a = weights[i]
        p = transitions[i, 0]
        for j in range(i + 1, n):
            structural[i, j] = structural[j, i] = np.count_nonzero(a != variants[j], axis=(1, 2)).min()
            dynamical[i, j] = dynamical[j, i] = np.linalg.norm(
                transitions[j] - p, axis=(1, 2)).min()
    return structural, dynamical


def classical_mds(distances: np.ndarray, dimensions: int = 2) -> tuple[np.ndarray, dict]:
    """Classical metric MDS by double centering squared distances."""
    distances = np.asarray(distances, dtype=float)
    if distances.ndim != 2 or distances.shape[0] != distances.shape[1]:
        raise ValueError("Expected a square distance matrix.")
    if not np.allclose(distances, distances.T) or not np.allclose(np.diag(distances), 0):
        raise ValueError("Distances must be symmetric with zero diagonal.")
    if len(distances) < 2:
        raise ValueError("MDS needs at least two motifs.")
    d2 = distances**2
    gram = -0.5 * (d2 - d2.mean(axis=0)[None, :] - d2.mean(axis=1)[:, None] + d2.mean())
    values, vectors = np.linalg.eigh(gram)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    positive = np.maximum(values[:dimensions], 0)
    coordinates = vectors[:, :dimensions] * np.sqrt(positive)
    for axis in range(coordinates.shape[1]):
        pivot = np.argmax(np.abs(coordinates[:, axis]))
        if coordinates[pivot, axis] < 0:
            coordinates[:, axis] *= -1
    distances_2d = np.linalg.norm(coordinates[:, None, :] - coordinates[None, :, :], axis=2)
    upper = np.triu_indices(len(distances), 1)
    stress = np.sqrt(np.sum((distances[upper] - distances_2d[upper])**2) /
                     np.sum(distances[upper]**2))
    diagnostics = {
        "positive_inertia_2d": float(positive.sum() / values[values > 0].sum()),
        "negative_eigenvalue_mass": float(-values[values < 0].sum() / np.abs(values).sum()),
        "normalized_stress_2d": float(stress),
    }
    return coordinates, diagnostics
