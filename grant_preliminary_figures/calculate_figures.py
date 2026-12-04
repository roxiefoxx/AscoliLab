"""Reproduce the two grant figures without changing any pre-existing outputs.

Run from any directory: python calculate_figures.py
Dependencies: numpy, scipy, pandas, threadpoolctl. See FIGURE_AUDIT.md.
"""
from pathlib import Path
import hashlib
import json
import platform
import sys

import numpy as np
import pandas as pd
import scipy
from scipy.linalg import block_diag, expm, svdvals
from scipy.optimize import linear_sum_assignment, minimize_scalar
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
MATRIX = ROOT / "non-normal_matrices/data/mij_matrix.csv"
NETLIST = ROOT / "non-normal_matrices/data/mij_netlist.csv"


def alpha(a):
    return float(np.linalg.eigvals(a).real.max())


def normal_control(eigenvalues):
    """Real normal operator: real scalar blocks and conjugate-pair rotation blocks."""
    blocks = []
    for z in eigenvalues:
        if abs(z.imag) < 1e-10:
            blocks.append(np.array([[z.real]]))
        elif z.imag > 0:
            blocks.append(np.array([[z.real, -z.imag], [z.imag, z.real]]))
    return block_diag(*blocks)


def main():
    frame = pd.read_csv(MATRIX, index_col=0)
    labels = frame.index.tolist()
    assert frame.shape == (85, 85) and labels == frame.columns.tolist()
    assert not frame.index.has_duplicates
    disk = frame.to_numpy(dtype=np.float64)
    a = disk.T.copy()  # receiver rows, sender columns
    net = pd.read_csv(NETLIST)
    assert not net.duplicated(["pre_neuron", "post_neuron"]).any()
    metadata = pd.concat([
        net[["pre_neuron", "pre_ei"]].rename(columns={"pre_neuron": "name", "pre_ei": "ei"}),
        net[["post_neuron", "post_ei"]].rename(columns={"post_neuron": "name", "post_ei": "ei"}),
    ]).drop_duplicates()
    assert not metadata.name.duplicated().any()
    classes = metadata.set_index("name").loc[labels, "ei"].str.lower()
    e = np.flatnonzero(classes.to_numpy() == "e")
    i = np.flatnonzero(classes.to_numpy() == "i")
    assert (len(e), len(i)) == (32, 53)
    assert (a[:, e] >= 0).all() and (a[:, i] <= 0).all()
    reconstructed = net.pivot(index="post_neuron", columns="pre_neuron", values="m_ij")
    reconstructed = reconstructed.reindex(index=labels, columns=labels).fillna(0).to_numpy()
    residual = np.linalg.norm(a-reconstructed) / np.linalg.norm(a)
    assert residual < 1e-12
    assert np.allclose(net.m_ij, net.w_ij * net.kappa_j, rtol=1e-12, atol=1e-12)
    pd.DataFrame({"cell_type": labels, "class": classes.to_numpy()}).to_csv(OUT / "cell_type_classes.csv", index=False)

    metrics = {
        "environment": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
                        "pandas": pd.__version__, "platform": platform.platform(), "dtype": "float64", "blas_threads": 1},
        "orientation": {"on_disk": "sender_by_receiver", "analyzed": "receiver_by_sender",
                        "netlist_relative_residual": float(residual),
                        "untransposed_relative_residual": float(np.linalg.norm(disk-reconstructed)/np.linalg.norm(a)),
                        "n_types": 85, "n_excitatory": len(e), "n_inhibitory": len(i),
                        "n_netlist_rows": len(net), "nonzero_diagonal": int(np.count_nonzero(np.diag(a))),
                        "dale_violations": 0},
        "variants": {}, "checks": {},
    }
    inputs = [MATRIX, NETLIST]
    gain_rows, schur_rows = [], []
    # Prespecified grid; endpoints and analytic boundaries are not inferred from rounded grid values.
    gains = np.linspace(0.75, 1.05, 301)
    for variant in ("retained", "removed"):
        av = a.copy()
        if variant == "removed":
            np.fill_diagonal(av, 0)
        rho = float(np.abs(np.linalg.eigvals(av)).max())
        w = av / rho  # independent normalization of each variant
        ee, ei = w[np.ix_(e,e)], w[np.ix_(e,i)]
        ie, ii = w[np.ix_(i,e)], w[np.ix_(i,i)]
        aw, ae = alpha(w), alpha(ee)
        lower, upper = 1/ae, 1/aw
        pd.DataFrame(w, index=labels, columns=labels).to_csv(OUT / f"W_{variant}_post_by_pre.csv")
        metrics["variants"][variant] = {
            "raw_spectral_radius": rho, "normalized_spectral_radius": float(np.abs(np.linalg.eigvals(w)).max()),
            "alpha_W": aw, "alpha_W_EE": ae, "isn_lower": lower, "isn_upper": upper,
            "isn_width": upper-lower, "alpha_J_g095": alpha(.95*w-np.eye(85)),
            "alpha_JEE_g095": alpha(.95*ee-np.eye(len(e))),
            "alpha_JEE_g085": alpha(.85*ee-np.eye(len(e))),
        }
        for g in gains:
            aj = alpha(g*w-np.eye(85))
            ae_j = alpha(g*ee-np.eye(len(e)))
            assert np.isclose(aj, g*aw-1, atol=1e-12)
            assert np.isclose(ae_j, g*ae-1, atol=1e-12)
            gain_rows.append({"variant": variant, "gain": g, "alpha_J_per_tau": aj,
                              "alpha_JEE_per_tau": ae_j, "ISN": aj < -1e-10 and ae_j > 1e-10})
        for g in [.85, .95, 1.0]:
            for z, name in [(g*aw, "dominant_eigenvalue"), (1.0, "steady_state")]:
                eff = g*ee + g*ei @ np.linalg.solve(z*np.eye(len(i))-g*ii, g*ie)
                schur_rows.append({"variant": variant, "gain": g, "evaluation": name, "z": z,
                                   "alpha_direct_E": g*ae, "alpha_effective_E": alpha(eff)})
        if variant == "retained":
            main_w = w
    pd.DataFrame(gain_rows).to_csv(OUT / "gain_sweep.csv", index=False)
    pd.DataFrame(schur_rows).to_csv(OUT / "schur_checks.csv", index=False)

    s = svdvals(main_w)
    cumulative = np.cumsum(s*s)/np.sum(s*s)
    pd.DataFrame({"rank": np.arange(1,86), "singular_value": s,
                  "cumulative_squared_fraction": cumulative}).to_csv(OUT / "singular_values.csv", index=False)
    metrics["compressibility"] = {str(k): float(cumulative[k-1]) for k in [2,3,5]}
    low_path = ROOT / "non-normal_matrices/outputs/mij_paper_replication/low_rank_matrix_errors.csv"
    low = pd.read_csv(low_path).set_index("rank")
    metrics["checks"]["saved_svd_fraction_max_abs_error"] = max(abs(cumulative[k-1]-low.loc[k,"variance_explained"]) for k in [2,3,5])
    inputs.append(low_path)

    j = .95*main_w - np.eye(85)
    eig = np.linalg.eigvals(j)
    jn = normal_control(eig)
    assert jn.shape == j.shape
    distances = np.abs(eig[:,None]-np.linalg.eigvals(jn)[None,:])
    rr, cc = linear_sum_assignment(distances)
    spectral_error = float(distances[rr,cc].max())
    normal_error = float(np.linalg.norm(jn@jn.T-jn.T@jn))
    assert spectral_error < 1e-12 and normal_error < 1e-12
    pd.DataFrame(jn).to_csv(OUT / "normal_surrogate.csv", index=False)
    pd.DataFrame(j, index=labels, columns=labels).to_csv(OUT / "J_retained_g095.csv")
    def growth(t):
        return float(svdvals(expm(j*float(t)))[0])
    saved_path = ROOT / "jacobian_analysis/outputs/01_jacobian_construction/transient_envelope.csv"
    saved = pd.read_csv(saved_path)
    recomputed = np.array([growth(t) for t in saved.time])
    assert np.allclose(recomputed, saved.growth, rtol=1e-11, atol=1e-11)
    k = int(np.argmax(recomputed))
    metrics["checks"]["saved_envelope_max_abs_error"] = float(np.max(abs(recomputed-saved.growth)))
    inputs.append(saved_path)
    # Full-horizon 0.01-tau grid; independently refine every resolved local maximum.
    times = np.linspace(0,40,4001)
    curve = np.array([growth(t) for t in times])
    local = np.flatnonzero((curve[1:-1] > curve[:-2]) & (curve[1:-1] > curve[2:]))+1
    optima = [minimize_scalar(lambda t:-growth(t), bounds=(times[k-1],times[k+1]),
                             method="bounded", options={"xatol":1e-11}) for k in local]
    candidates = [(0.,curve[0]), (40.,curve[-1])] + [(o.x,-o.fun) for o in optima]
    peak_t, peak_g = max(candidates, key=lambda p:p[1])
    # Independent wider bracket checks numerical optimizer agreement, not a global proof.
    wide = minimize_scalar(lambda t:-growth(t),bounds=(1.,1.5),method="bounded",options={"xatol":1e-11})
    assert abs(-wide.fun-peak_g)<1e-9
    checks_t = [0.,1.2,peak_t,10.,40.]
    control_error = max(abs(svdvals(expm(jn*t))[0]-np.exp(alpha(j)*t)) for t in checks_t)
    assert control_error < 1e-12
    metrics["transient"] = {
        "alpha_J": alpha(j), "numerical_abscissa": float(np.linalg.eigvalsh((j+j.T)/2).max()),
        "original_grid_step": .1, "original_grid_start": float(saved.time.min()), "original_grid_end": float(saved.time.max()),
        "original_sampled_peak_time": float(saved.time.iloc[k]), "original_sampled_peak_gain": float(recomputed[k]),
        "refined_grid_step": .01, "n_local_maxima_resolved": len(local),
        "refined_peak_time": float(peak_t), "refined_peak_gain": float(peak_g),
        "gain_at_40": float(curve[-1]), "normal_surrogate_spectrum_max_error": spectral_error,
        "normal_surrogate_commutator_norm": normal_error, "normal_surrogate_envelope_error": float(control_error),
        "surrogate_max_gain": 1., "complex_eigenvalues": int(np.count_nonzero(abs(eig.imag)>1e-10)),
        "peak_status": "numerically resolved maximum on [0,40]; no interval-arithmetic global certificate",
    }
    pd.DataFrame({"time_over_tau": times, "operator_norm": curve,
                  "normal_control": np.exp(alpha(j)*times)}).to_csv(OUT / "transient_curve.csv", index=False)
    # Source comparison: compatible exact copies, and the existing saved Jacobian.
    for relative in ["jacobian_analysis/matrices/mij_matrix.csv", "inhib_modulation/matrices/mij_matrix.csv"]:
        p=ROOT/relative
        b=pd.read_csv(p,index_col=0).loc[labels,labels].to_numpy()
        err=float(np.linalg.norm(disk-b)/np.linalg.norm(disk))
        assert err < 1e-12
        metrics["checks"][relative]=err
        inputs.append(p)
    p=ROOT/"jacobian_analysis/outputs/01_jacobian_construction/jacobian_post_by_pre.csv"
    b=pd.read_csv(p,index_col=0).loc[labels,labels].to_numpy()
    metrics["checks"]["saved_J_relative_error"]=float(np.linalg.norm(j-b)/np.linalg.norm(j))
    assert metrics["checks"]["saved_J_relative_error"] < 1e-12
    inputs.append(p)
    for relative in ["jacobian_analysis/jacobian_core.py", "jacobian_analysis/01_jacobian_construction.ipynb",
                     "inhib_modulation/notebooks/02_inhibitory_modulation_analysis.ipynb",
                     "inhib_modulation/outputs/02_inhibitory_modulation_analysis/schur_summary_by_variant.csv",
                     "non-normal_matrices/analyses/connectivity_methods.py", "PROJECT_CONTEXT.md",
                     "docs/FINDINGS.md", "docs/ISN_PARADOX_PLAN.md"]:
        inputs.append(ROOT/relative)
    metrics["source_sha256"]={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    (OUT/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    print(json.dumps({"compressibility":metrics["compressibility"],"transient":metrics["transient"],
                      "variants":metrics["variants"]},indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
