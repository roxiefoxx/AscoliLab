"""Project-local ablations of E/I-coloured, induced three-cell-type patterns.

Use the original regional nodes, keep within-type recurrence on the diagonal,
and classify topology with this project's Rees/DHL mapping.
"""
from dataclasses import dataclass
from itertools import combinations, permutations

import numpy as np
import pandas as pd

from rees_figure7 import REES_TO_DHL
from weighted_motif_null import PAIR_ORDER, CODE2CLASS, TRIAD_CLASSES
from self_connection_analysis import transformed_matrix, radius

PERMS = list(permutations(range(3)))
CLASS_TO_REES = {v: k for k, v in REES_TO_DHL.items()}
METRICS = ['d_rho', 'd_henrici', 'd_gain', 'ss_shape']


def permute_code(code, perm):
    edges = {(perm[a], perm[b]) for bit, (a, b) in enumerate(PAIR_ORDER)
             if code & (1 << bit)}
    return sum(1 << bit for bit, pair in enumerate(PAIR_ORDER) if pair in edges)


def permute_colour(colour, perm):
    return sum(1 << perm[i] for i in range(3) if colour & (1 << i))


def build_coloured_tables():
    """Permutation-invariant pattern and vertex-orbit lookups; E=1, I=0."""
    keys = np.full((64, 8), -1, dtype=int)
    vertices = np.full((64, 8, 3), -1, dtype=int)
    for code in range(64):
        if CLASS_TO_REES[TRIAD_CLASSES[CODE2CLASS[code]]].startswith('-'):
            continue
        for colour in range(8):
            variants = [8 * permute_code(code, p) + permute_colour(colour, p) for p in PERMS]
            keys[code, colour] = min(variants)
            for i in range(3):
                vertices[code, colour, i] = min(v for p, v in zip(PERMS, variants) if p[i] == 0)
    unique = sorted(set(keys[keys >= 0]))
    ids = {key: i for i, key in enumerate(unique)}
    vkeys = sorted(set(vertices[vertices >= 0]), key=lambda k: (ids[keys[k // 8, k % 8]], k))
    vids = {key: i for i, key in enumerate(vkeys)}
    lookup = np.array([ids.get(k, -1) for k in keys.ravel()]).reshape(keys.shape)
    vlookup = np.array([vids.get(k, -1) for k in vertices.ravel()]).reshape(vertices.shape)
    rows, seen = [], {}
    for key in unique:
        code, colour = divmod(key, 8)
        cls = TRIAD_CLASSES[CODE2CLASS[code]]
        rees = CLASS_TO_REES[cls]
        seen[cls] = seen.get(cls, 0) + 1
        ne = colour.bit_count()
        labels = [('E' if colour & (1 << i) else 'I') + str(i + 1) for i in range(3)]
        structure = '; '.join(f'{labels[a]} -> {labels[b]}' for bit, (a, b) in enumerate(PAIR_ORDER)
                              if code & (1 << bit))
        rows.append(dict(pattern=f'{rees}.{seen[cls]}', triad_class=cls, rees=rees,
                         composition=f'{ne}E{3-ne}I', structure=structure,
                         canonical_key=key, n_excitatory=ne))
    meta = pd.DataFrame(rows)
    vcols = pd.DataFrame([dict(column=i, pattern_id=ids[keys[k // 8, k % 8]],
                              pattern=meta.iloc[ids[keys[k // 8, k % 8]]].pattern)
                         for i, k in enumerate(vkeys)])
    return lookup, vlookup, meta, vcols


@dataclass
class TriadSet:
    types: np.ndarray
    code: np.ndarray
    pattern: np.ndarray
    colour: np.ndarray


def enumerate_triads(data, lookup):
    """Return a connected census for ablation and a catalog of ALL combinations."""
    matrix = data['matrix']
    triples = np.array(list(combinations(range(len(matrix)), 3)), dtype=int)
    codes = np.zeros(len(triples), dtype=int)
    for bit, (a, b) in enumerate(PAIR_ORDER):
        codes |= (matrix[triples[:, a], triples[:, b]] != 0).astype(int) << bit
    colours = ((np.asarray(data['ei'])[triples] == 'E') * (1 << np.arange(3))).sum(axis=1)
    patterns = lookup[codes, colours]
    classes = np.asarray(TRIAD_CLASSES)[CODE2CLASS[codes]]
    names = np.asarray(data['labels'])[triples]
    table = pd.DataFrame({'node_1': names[:, 0], 'node_2': names[:, 1], 'node_3': names[:, 2],
                          'triad_class': classes, 'rees': [CLASS_TO_REES[c] for c in classes],
                          'connected': patterns >= 0, 'pattern_id': patterns,
                          'n_self': (np.diag(matrix)[triples] != 0).sum(axis=1)})
    keep = patterns >= 0
    return TriadSet(triples[keep], codes[keep], patterns[keep], colours[keep]), table


def edge_participation(ts, edges, n_patterns):
    edge_ids = {tuple(e): i for i, e in enumerate(edges)}
    result = np.zeros((len(edges), n_patterns), dtype=int)
    for nodes, code, pattern in zip(ts.types, ts.code, ts.pattern):
        for bit, (a, b) in enumerate(PAIR_ORDER):
            if code & (1 << bit):
                result[edge_ids[(nodes[a], nodes[b])], pattern] += 1
    return result


def coloured_vertex_features(ts, n_nodes, lookup, n_columns):
    result = np.zeros((n_nodes, n_columns), dtype=int)
    for pos in range(3):
        np.add.at(result, (ts.types[:, pos], lookup[ts.code, ts.colour, pos]), 1)
    return result


def ablate(matrix, edges, selected):
    result = matrix.copy()
    selected_edges = edges[np.asarray(selected, dtype=int)]
    result[selected_edges[:, 0], selected_edges[:, 1]] = 0
    return result


def spearman(a, b):
    """Use average ranks for ties, including disconnected steady-state entries."""
    a, b = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


class Dynamics:
    def __init__(self, matrix, labels, target=.95, drive_type='DG Granule'):
        if not 0 < target < 1:
            raise ValueError('target must be strictly between 0 and 1')
        self.rho0 = radius(matrix)
        if self.rho0 <= 0:
            raise ValueError('Intact matrix must have positive spectral radius')
        self.target = target
        self.scale = target / self.rho0
        self.drive = np.array([x == drive_type for x in labels], dtype=float)
        if self.drive.sum() != 1:
            raise ValueError(f'Expected exactly one drive node: {drive_type}')
        self.identity = np.eye(len(matrix))

    def evaluate(self, matrix):
        operator = matrix.T
        eigenvalues = np.linalg.eigvals(operator)
        rho = float(np.abs(eigenvalues).max())
        fro2 = float(np.square(operator).sum())
        henrici = np.sqrt(max(fro2 - np.square(np.abs(eigenvalues)).sum(), 0) / fro2) if fro2 else 0.
        rho_fixed = self.scale * rho
        ones = np.ones(len(matrix))
        gain = (np.linalg.norm(np.linalg.solve(self.identity - self.scale * operator, ones))
                / np.linalg.norm(ones)) if rho_fixed < 1 else np.nan
        renormalized = operator * (self.target / rho) if rho > 0 else operator * self.scale
        steady = np.linalg.solve(self.identity - renormalized, self.drive)
        return dict(rho=rho, rho_fixed=rho_fixed, henrici=henrici, gain=gain, steady=steady)


def score(reference, changed):
    return dict(d_rho=changed['rho'] / reference['rho'] - 1,
                d_henrici=changed['henrici'] - reference['henrici'],
                d_gain=changed['gain'] / reference['gain'] - 1,
                ss_shape=1 - spearman(reference['steady'], changed['steady']))


def fdr(pvalues):
    pvalues = np.asarray(pvalues, dtype=float)
    ok = np.isfinite(pvalues)
    result = np.full(pvalues.shape, np.nan)
    p = pvalues[ok]
    order = np.argsort(p)
    adjusted = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    restored = np.empty(len(p))
    restored[order] = np.minimum(adjusted, 1)
    result[ok] = restored
    return result


def null_summary(observed, samples):
    samples = np.asarray(samples)
    valid = samples[np.isfinite(samples)]
    if not len(valid):
        return dict(mean=np.nan, sd=np.nan, z=np.nan, p=np.nan, n_valid=0)
    mean, sd = float(valid.mean()), float(valid.std(ddof=1)) if len(valid) > 1 else 0.
    # Rank-tail Monte Carlo p; no normal approximation. Missing unstable gains
    # invalidate the test rather than being silently treated as random omissions.
    p = min(1., 2 * min(1 + np.count_nonzero(valid >= observed),
                        1 + np.count_nonzero(valid <= observed)) / (len(valid) + 1))
    if not np.isfinite(observed) or len(valid) != len(samples):
        p = np.nan
    return dict(mean=mean, sd=sd, z=(observed - mean) / sd if sd > 0 else np.nan,
                p=p, n_valid=len(valid))


def structural_ablation(data, edges, participation, meta, lens='signed_log1p',
                        n_null=199, seed=0, target=.95, budget=None, drive_type='DG Granule'):
    """Remove pattern-carrying OFF-DIAGONAL edges from the full original matrix.

    Nulls match edge count; the matched null additionally matches source sign,
    magnitude tertile and total motif-participation tertile. Diagonals stay fixed.
    """
    if n_null < 2:
        raise ValueError('At least two null draws are required')
    if np.any(edges[:, 0] == edges[:, 1]):
        raise ValueError('Pattern ablation edges must be off-diagonal')
    rng = np.random.default_rng(seed)
    matrix = transformed_matrix(data['matrix'], lens)
    dynamics = Dynamics(matrix, data['labels'], target, drive_type)
    reference = dynamics.evaluate(matrix)
    weights = matrix[edges[:, 0], edges[:, 1]]
    def bins(x):
        return np.digitize(x, np.quantile(x, [1/3, 2/3]))
    strata = bins(np.abs(weights)) + 3 * bins(participation.sum(axis=1)) + 9 * (weights < 0)
    pools = {s: np.flatnonzero(strata == s) for s in np.unique(strata)}
    uniform_cache, rows = {}, []
    def evaluate(which):
        values = score(reference, dynamics.evaluate(ablate(matrix, edges, which)))
        return [values[m] for m in METRICS]
    for pid, pattern in enumerate(meta.pattern):
        available = np.flatnonzero(participation[:, pid] > 0)
        if not len(available):
            continue
        selected = available
        if budget is not None and len(available) > budget:
            order = np.lexsort((rng.random(len(available)), -participation[available, pid]))
            selected = available[order[:budget]]
        count = len(selected)
        observed = evaluate(selected)
        if count not in uniform_cache:
            uniform_cache[count] = np.array([evaluate(rng.choice(len(edges), count, replace=False))
                                            for _ in range(n_null)])
        needs = {s: int(np.count_nonzero(strata[selected] == s)) for s in pools}
        matched = np.array([evaluate(np.concatenate([rng.choice(pools[s], n, replace=False)
                                                     for s, n in needs.items() if n]))
                            for _ in range(n_null)])
        row = dict(pattern=pattern, lens=lens, n_removed=count, n_available=len(available),
                   abs_coupling_removed=float(np.abs(weights[selected]).sum()),
                   baseline_rho=target, intact_scale=dynamics.scale,
                   rho_fixed=target * (1 + observed[0]),
                   destabilised=bool(target * (1 + observed[0]) >= 1), n_null=n_null)
        for j, metric in enumerate(METRICS):
            row[metric] = observed[j]
            for name, samples in [('uniform', uniform_cache[count]), ('matched', matched)]:
                for stat, value in null_summary(observed[j], samples[:, j]).items():
                    row[f'{metric}_{stat}_{name}'] = value
        rows.append(row)
    result = pd.DataFrame(rows)
    for metric in METRICS:
        result[f'{metric}_q_matched'] = fdr(result[f'{metric}_p_matched'])
    return result.merge(meta, on='pattern', validate='one_to_one')


def type_level_design(data, orbit_counts, target=.95, drive_type='DG Granule'):
    matrix = transformed_matrix(data['matrix'], 'signed_log1p')
    dynamics = Dynamics(matrix, data['labels'], target, drive_type)
    y = dynamics.evaluate(matrix)['steady']
    offdiag = matrix.copy()
    np.fill_diagonal(offdiag, 0)
    binary = offdiag != 0
    names = ['is_excitatory', 'in_degree', 'out_degree', 'in_abs_strength',
             'out_abs_strength', 'reciprocal_degree', 'has_self', 'signed_self_weight']
    base = np.column_stack([np.asarray(data['ei']) == 'E',
                            np.log1p(binary.sum(axis=0)), np.log1p(binary.sum(axis=1)),
                            np.log1p(np.abs(offdiag).sum(axis=0)), np.log1p(np.abs(offdiag).sum(axis=1)),
                            np.log1p((binary & binary.T).sum(axis=1)),
                            np.diag(matrix) != 0, np.diag(matrix)])
    # Standardization belongs inside training folds, never on the full data.
    return np.column_stack([base, np.log1p(orbit_counts)]), y, names


def make_folds(n, n_repeat=10, k=5, seed=7):
    rng = np.random.default_rng(seed)
    return [np.array_split(rng.permutation(n), k) for _ in range(n_repeat)]


def ridge_predict(train_x, train_y, test_x, penalty):
    mean, sd = train_x.mean(axis=0), train_x.std(axis=0)
    sd[sd == 0] = 1
    a, b = (train_x - mean) / sd, (test_x - mean) / sd
    y0 = train_y.mean()
    if a.shape[1] <= a.shape[0]:
        coef = np.linalg.solve(a.T @ a + penalty * np.eye(a.shape[1]), a.T @ (train_y - y0))
        return b @ coef + y0
    dual = np.linalg.solve(a @ a.T + penalty * np.eye(a.shape[0]), train_y - y0)
    return (b @ a.T) @ dual + y0


def oof_r2(features, target, folds, penalty):
    results = []
    denominator = np.square(target - target.mean()).sum()
    for repeat in folds:
        pred = np.empty_like(target)
        for test in repeat:
            train = np.setdiff1d(np.arange(len(target)), test)
            pred[test] = ridge_predict(features[train], target[train], features[test], penalty)
        results.append(1 - np.square(pred - target).sum() / denominator if denominator else np.nan)
    return np.array(results)


def predictive_ablation(features, target, n_base, vcols, meta, folds, penalty=10.):
    """Paired repeated-CV effects, descriptive SDs; no independent-repeat p-values."""
    full = oof_r2(features, target, folds, penalty)
    base = oof_r2(features[:, :n_base], target, folds, penalty)
    rows = []
    for pid, pattern in enumerate(meta.pattern):
        columns = n_base + vcols.loc[vcols.pattern_id == pid, 'column'].to_numpy()
        drop = np.setdiff1d(np.arange(features.shape[1]), columns)
        solo = np.r_[np.arange(n_base), columns]
        without = oof_r2(features[:, drop], target, folds, penalty)
        alone = oof_r2(features[:, solo], target, folds, penalty)
        row = dict(pattern=pattern, r2_full=full.mean(), r2_base_only=base.mean(),
                   r2_without=without.mean(), r2_solo=alone.mean(), ridge_penalty=penalty)
        for name, differences in [('lopo', full - without), ('solo', alone - base)]:
            row[f'd_{name}'] = differences.mean()
            row[f'd_{name}_sd'] = differences.std(ddof=1)
            row[f'd_{name}_pos_frac'] = (differences > 0).mean()
        rows.append(row)
    return pd.DataFrame(rows).merge(meta, on='pattern', validate='one_to_one')
