#!/usr/bin/env python3
"""Preliminary-results figures for the BRAIN R01 Research Strategy.

Usage:  python compute_and_plot_figures.py <AscoliLab root>

Reads   jacobian_analysis/matrices/mij_matrix.csv  (on-disk M[pre, post])
        jacobian_analysis/matrices/mij_netlist.csv (E/I labels)
        jacobian_analysis/outputs/01_jacobian_construction/transient_envelope.csv
            (saved envelope, used only as a reproduction check)
Writes  grant_preliminary_figures/ only (figures, data/, verification.json).
No existing project output is modified.

Conventions
-----------
W = matrix with post (rows) x pre (columns), i.e. W[i, j] = influence of j on i.
Each variant is normalised independently so that spectral radius rho(W) = 1.
  W_ws : all 85 types, within-type (diagonal) connections retained
  W_ns : same, with the diagonal (within-type population coupling) set to zero
Rate model: tau dx/dt = -x + g W x, time measured in units of tau (tau = 1).
Jacobian    J(g) = g W - I, stable iff alpha(J) = max Re eig(J) < 0.
Excitatory-only subsystem: J_EE(g) = g W_EE - I_E (inhibitory rates clamped).
"""
import sys, json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(sys.argv[1])
OUT = ROOT / "grant_preliminary_figures"
FIG = OUT / "linux_pipeline"   # isolated from the Windows pipeline outputs
DATA = FIG / "data"
DATA.mkdir(parents=True, exist_ok=True)

G_CANON = 0.95           # canonical operating gain (equals rho of the within-type-retained W before rescaling)
T_MAX, DT = 40.0, 0.01   # transient horizon (units of tau) and grid step
RNG_SEED = 0
V = {}                   # verification record written to verification.json

# ---------------------------------------------------------------- loading
mat = pd.read_csv(ROOT / "jacobian_analysis/matrices/mij_matrix.csv", index_col=0)
labels = list(mat.index)
assert list(mat.columns) == labels, "matrix is not square with matching labels"
M_disk = mat.values.astype(float)
V["n_types"] = len(labels)

net = pd.read_csv(ROOT / "jacobian_analysis/matrices/mij_netlist.csv")
ei = {}
for _, r in net.iterrows():
    ei[r.pre_neuron] = r.pre_ei
    ei[r.post_neuron] = r.post_ei
ei_vec = np.array([ei[l] for l in labels])
is_E = ei_vec == "e"
is_I = ei_vec == "i"
V["n_excitatory"] = int(is_E.sum())
V["n_inhibitory"] = int(is_I.sum())
assert is_E.sum() + is_I.sum() == len(labels), "unclassified types present"

# Orientation check (Dale's law). Rows of the disk file are expected to be PRE.
def sign_purity(block, expect_positive):
    v = block[block != 0]
    return float(np.mean(v > 0)) if expect_positive else float(np.mean(v < 0))

p_EI = sign_purity(M_disk[np.ix_(is_E, is_I)], True)    # E pre -> I post must be >0
p_IE = sign_purity(M_disk[np.ix_(is_I, is_E)], False)   # I pre -> E post must be <0
V["dale_purity_disk_rows_pre"] = {"E_to_I_positive": p_EI, "I_to_E_negative": p_IE}
assert p_EI == 1.0 and p_IE == 1.0, "orientation check failed; disk rows are not pre"
W_raw = M_disk.T.copy()  # now W[post, pre]

# Diagonal (within-type population coupling) statistics
diag = np.diag(W_raw)
V["diagonal_nonzero_types"] = int(np.sum(diag != 0))
V["diagonal_total_abs_fraction_of_weight"] = float(np.sum(np.abs(diag)) / np.sum(np.abs(W_raw)))

def rho(A):
    return float(np.max(np.abs(np.linalg.eigvals(A))))

def alpha(A):
    return float(np.max(np.linalg.eigvals(A).real))

# Independent normalisation of each variant to rho = 1
s_ws = rho(W_raw)
W_ws = W_raw / s_ws
W_nsr = W_raw.copy()
np.fill_diagonal(W_nsr, 0.0)
s_ns = rho(W_nsr)
W_ns = W_nsr / s_ns
V["raw_spectral_radius_with_self"] = s_ws
V["raw_spectral_radius_no_self"] = s_ns
V["rho_W_ws"] = rho(W_ws)
V["alpha_W_ws"] = alpha(W_ws)
V["rho_W_ns"] = rho(W_ns)
V["alpha_W_ns"] = alpha(W_ns)

E = np.where(is_E)[0]
W_ws_EE = W_ws[np.ix_(E, E)]
W_ns_EE = W_ns[np.ix_(E, E)]
V["alpha_W_EE_ws"] = alpha(W_ws_EE)
V["alpha_W_EE_ns"] = alpha(W_ns_EE)

# ---------------------------------------------------------------- Figure 1A
sv = np.linalg.svd(W_ws, compute_uv=False)
cum = np.cumsum(sv**2) / np.sum(sv**2)
sv_ns = np.linalg.svd(W_ns, compute_uv=False)
cum_ns = np.cumsum(sv_ns**2) / np.sum(sv_ns**2)
V["cumfrac_ws_rank2_3_5_10"] = {k: float(cum[k-1]) for k in (2, 3, 5, 10)}
V["cumfrac_ns_rank2_3_5_10"] = {k: float(cum_ns[k-1]) for k in (2, 3, 5, 10)}
pd.DataFrame({"rank": np.arange(1, len(sv)+1), "singular_value_W_ws": sv,
              "cum_fraction_sq_W_ws": cum, "singular_value_W_ns": sv_ns,
              "cum_fraction_sq_W_ns": cum_ns}).to_csv(DATA / "fig1A_singular_values.csv", index=False)

# ---------------------------------------------------------------- Figure 1B
def expm_ss(A):
    """exp(A) by scaling and squaring with a truncated Taylor series (numpy only)."""
    nrm = np.linalg.norm(A, 1)
    s = int(np.ceil(np.log2(nrm / 0.5))) if nrm > 0.5 else 0
    B = A / (2.0 ** s)
    I = np.eye(A.shape[0], dtype=A.dtype)
    Ex = I.copy()
    term = I.copy()
    for k in range(1, 30):
        term = term @ B / k
        Ex = Ex + term
        if np.linalg.norm(term, 1) < 1e-18:
            break
    for _ in range(s):
        Ex = Ex @ Ex
    return Ex

J = G_CANON * W_ws - np.eye(len(labels))
V["J_spectral_abscissa_alpha"] = alpha(J)
V["J_spectral_radius"] = rho(J)
V["J_numerical_abscissa"] = float(np.max(np.linalg.eigvalsh((J + J.T) / 2)))
V["J_condition_number_eigvec_proxy_norm2"] = float(np.linalg.cond(J))
V["slowest_time_constant_tau"] = float(-1.0 / alpha(J))

t_grid = np.round(np.arange(0.0, T_MAX + DT / 2, DT), 10)
Gj = np.array([np.linalg.norm(expm_ss(J * t), 2) for t in t_grid])

# Normal, spectrum-matched surrogate: same eigenvalues, unitary eigenbasis
rng = np.random.default_rng(RNG_SEED)
lam = np.linalg.eigvals(J)
Z = rng.standard_normal((len(lam), len(lam))) + 1j * rng.standard_normal((len(lam), len(lam)))
Q, _ = np.linalg.qr(Z)
Jn = Q @ np.diag(lam) @ Q.conj().T
Gn = np.array([np.linalg.norm(expm_ss(Jn * t), 2) for t in t_grid])
Gn_analytic = np.exp(alpha(J) * t_grid)
V["surrogate_max_abs_dev_from_exp_alpha_t"] = float(np.max(np.abs(Gn - Gn_analytic)))
V["surrogate_max_gain"] = float(np.max(Gn))

i_max = int(np.argmax(Gj))
V["grid_max_gain_dt_0.01"] = float(Gj[i_max])
V["grid_max_gain_time_tau"] = float(t_grid[i_max])
V["G_at_horizon_end"] = float(Gj[-1])
# Refine the peak on a fine grid to see whether 27.11 is a sampled value or the true peak
t_fine = np.arange(max(0, t_grid[i_max]-0.1), t_grid[i_max]+0.1+1e-12, 0.0005)
G_fine = np.array([np.linalg.norm(expm_ss(J * t), 2) for t in t_fine])
j = int(np.argmax(G_fine))
V["refined_max_gain"] = float(G_fine[j])
V["refined_max_gain_time_tau"] = float(t_fine[j])
# Reproduce the saved 0.1-step envelope
env_path = ROOT / "jacobian_analysis/outputs/01_jacobian_construction/transient_envelope.csv"
if env_path.exists():
    saved = pd.read_csv(env_path)
    st = saved["time"].values
    sg = saved["growth"].values
    mine = np.array([np.linalg.norm(expm_ss(J * t), 2) for t in st[::10]])  # 0.1 spacing check on subset
    idx = np.arange(0, len(st), 10)
    V["saved_envelope_max_abs_diff_on_0.1_subset"] = float(np.max(np.abs(sg[idx] - mine[:len(idx)])))
    V["saved_envelope_max_gain"] = float(np.max(sg))
    V["saved_envelope_max_time"] = float(st[np.argmax(sg)])
pd.DataFrame({"time_tau": t_grid, "G_J": Gj, "G_normal_surrogate": Gn,
              "exp_alpha_t": Gn_analytic}).to_csv(DATA / "fig1B_transient_gain.csv", index=False)

# ---------------------------------------------------------------- Figure 2
g_grid = np.round(np.arange(0.80, 1.02 + 1e-9, 0.0005), 6)

def sweep(Wfull, WEE):
    af, ae = [], []
    for g in g_grid:
        af.append(alpha(g * Wfull - np.eye(Wfull.shape[0])))
        ae.append(alpha(g * WEE - np.eye(WEE.shape[0])))
    return np.array(af), np.array(ae)

af_ws, ae_ws = sweep(W_ws, W_ws_EE)
af_ns, ae_ns = sweep(W_ns, W_ns_EE)

def isn_window(af, ae):
    m = (af < 0) & (ae > 0)
    if not m.any():
        return None
    return float(g_grid[m].min()), float(g_grid[m].max())

win_ws = isn_window(af_ws, ae_ws)
win_ns = isn_window(af_ns, ae_ns)
V["ISN_window_numeric_with_self"] = win_ws
V["ISN_window_numeric_no_self"] = win_ns
V["ISN_window_analytic_with_self"] = [1.0 / V["alpha_W_EE_ws"], 1.0 / V["alpha_W_ws"]]
V["ISN_window_analytic_no_self"] = [1.0 / V["alpha_W_EE_ns"], 1.0 / V["alpha_W_ns"]]
for tag, Wf, WE in (("ws", W_ws, W_ws_EE), ("ns", W_ns, W_ns_EE)):
    V[f"at_g0.95_alpha_full_{tag}"] = alpha(G_CANON * Wf - np.eye(Wf.shape[0]))
    V[f"at_g0.95_alpha_EE_{tag}"] = alpha(G_CANON * WE - np.eye(WE.shape[0]))
V["at_g0.95_is_ISN_with_self"] = bool(V["at_g0.95_alpha_full_ws"] < 0 and V["at_g0.95_alpha_EE_ws"] > 0)
V["at_g0.95_is_ISN_no_self"] = bool(V["at_g0.95_alpha_full_ns"] < 0 and V["at_g0.95_alpha_EE_ns"] > 0)

pd.DataFrame({"g": g_grid, "alpha_full_ws": af_ws, "alpha_EE_ws": ae_ws,
              "alpha_full_ns": af_ns, "alpha_EE_ns": ae_ns}).to_csv(DATA / "fig2_abscissa_vs_gain.csv", index=False)

# ---------------------------------------------------------------- style
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8.5,
    "axes.titlesize": 9, "legend.fontsize": 7, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "axes.linewidth": 0.8, "lines.linewidth": 1.4,
    "pdf.fonttype": 42, "savefig.dpi": 300,
})
C_BLUE, C_ORANGE, C_GREY, C_BLACK = "#0072B2", "#E69F00", "#777777", "#000000"

def panel_label(ax, s):
    ax.text(-0.14, 1.04, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")

# ---------------------------------------------------------------- Figure 1
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8), constrained_layout=True)
ax = axs[0]
ks = np.arange(1, 11)
ax.plot(ks, 100 * cum[:10], "o-", color=C_BLUE, ms=3.5, label="within-type retained")
ax.plot(ks, 100 * cum_ns[:10], "s--", color=C_GREY, ms=3, label="within-type removed")
for k in (2, 3, 5):
    ax.annotate(f"{100*cum[k-1]:.2f}%", (k, 100*cum[k-1]), xytext=(6, -10),
                textcoords="offset points", fontsize=7, color=C_BLUE)
ax.set_xlabel("number of singular components, k")
ax.set_ylabel("cumulative fraction of squared\nsingular values (%)")
ax.set_xticks(ks)
ax.set_ylim(55, 101)
ax.legend(loc="lower right", frameon=False)
ax.grid(alpha=0.25, lw=0.5)
panel_label(ax, "A")

ax = axs[1]
ax.plot(t_grid, Gj, color=C_BLUE, label=r"$J=0.95\,W-I$ (within-type retained)")
ax.plot(t_grid, Gn, color=C_GREY, ls="--", label="normal, spectrum-matched surrogate")
ax.plot([t_grid[i_max]], [Gj[i_max]], "o", color=C_ORANGE, ms=4)
ax.annotate(f"peak {Gj[i_max]:.2f}\nat t = {t_grid[i_max]:.1f} $\\tau$",
            (t_grid[i_max], Gj[i_max]), xytext=(10, -4), textcoords="offset points", fontsize=7)
ax.set_xlabel(r"time, $t$ (units of $\tau$)")
ax.set_ylabel(r"$G(t)=\|e^{Jt}\|_2$")
ax.set_xlim(0, 12)
ax.set_ylim(0, 40)
ax.legend(loc="upper right", frameon=False)
ax.grid(alpha=0.25, lw=0.5)
panel_label(ax, "B")
fig.savefig(FIG / "figure1_connectivity_transient.png")
fig.savefig(FIG / "figure1_connectivity_transient.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Figure 2
ymin = min(af_ws.min(), ae_ws.min(), af_ns.min(), ae_ns.min()) - 0.02
ymax = max(af_ws.max(), ae_ws.max(), af_ns.max(), ae_ns.max()) + 0.02
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True, constrained_layout=True)
for ax, (af, ae, win, title, lab) in zip(axs, [
        (af_ws, ae_ws, win_ws, "within-type connections retained", "A"),
        (af_ns, ae_ns, win_ns, "within-type connections removed", "B")]):
    ax.axhline(0, color=C_BLACK, lw=0.7)
    if win is not None:
        ax.axvspan(win[0], win[1], color=C_ORANGE, alpha=0.22, lw=0,
                   label=f"ISN window {win[0]:.4f} < g < {win[1]:.4f}")
    ax.plot(g_grid, af, color=C_BLUE, label=r"full network $\alpha(J)$")
    ax.plot(g_grid, ae, color=C_ORANGE, ls="--", label=r"excitatory-only $\alpha(J_{EE})$")
    ax.axvline(G_CANON, color=C_GREY, ls=":", lw=1)
    ax.set_xlabel("gain, $g$")
    ax.set_title(title, fontsize=8.5)
    ax.set_xlim(g_grid[0], g_grid[-1])
    ax.set_ylim(ymin, ymax)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(loc="upper left", frameon=False, fontsize=6.5)
    panel_label(ax, lab)
axs[0].set_ylabel(r"spectral abscissa, $\alpha$ (per $\tau$)")
fig.savefig(FIG / "figure2_inhibitory_stability.png")
fig.savefig(FIG / "figure2_inhibitory_stability.pdf")
plt.close(fig)

with open(FIG / "verification.json", "w") as f:
    json.dump(V, f, indent=2, default=float)
print(json.dumps(V, indent=2, default=float))
