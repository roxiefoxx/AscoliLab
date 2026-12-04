"""Build and execute the continuous-time stability companion notebook."""

from __future__ import annotations

import base64
import io
import os
import sys
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat as nbf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output


ROOT = Path(__file__).resolve().parents[1] / "schur_decomp"
DEST = ROOT / "07_inhibitory_modulation_continuous_time.ipynb"

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
nb = nbf.v4.new_notebook(
    cells=[
        md("""# Continuous-time dynamical stability: with-self inhibitory sweep

## Summary

For the **assumed linear rate model** $\\tau\\dot r=-r+W_\\rho r+u$ with one shared time constant, the full-network Jacobian has leading real eigenvalue $-0.15$, $-0.05$, $-0.01$, and $0$ at target spectral radii $0.85$, $0.95$, $0.99$, and $1.00$. The E-only Jacobian crosses zero near target $\\rho=0.95976$. Thus $0.99$ is the only tested condition with a stable full network and unstable E-only block. At $1.00$ the full network is marginal and $(I-W_\\rho)^{-1}$ is singular.

These are **model diagnostics** for a chosen linearization. The connectivity CSV alone does not establish the neuronal input-output slopes, operating point, or time constants needed for a measured biological Jacobian."""),
        md("""## Context and method

- Input: `matrices/mij_matrix.csv` and `matrices/mij_netlist.csv`. CSV rows are sources; $W[\\mathrm{receiver},\\mathrm{source}]$ is the transpose. All self-connections remain.
- The only scaling is $W_\\rho=W_\\mathrm{raw}\\,\\rho/\\rho(W_\\mathrm{raw})$. Target **spectral radius** labels the sweep; it is not the continuous-time stability criterion.
- Assume a common $\\tau=1$ **model time unit** and unit input-output slope, so $J_\\mathrm{full}=(-I+W_\\rho)/\\tau$. The E-only Jacobian freezes inhibitory feedback: $J_E=(-I_E+W_{EE})/\\tau$.
- The continuous-time system is asymptotically stable when the **spectral abscissa** $a(J)=\\max_i\\Re\\lambda_i(J)<0$. An ISN candidate has $a(J_\\mathrm{full})<0$ and $a(J_E)>0$.
- With $u_i=1$ for all inhibitory cell types and zero direct E input, the stable equilibrium response is $\\Delta r=(I-W_\\rho)^{-1}u$. A negative mean among I cell types is the broad-I paradoxical population response. This equilibrium formula does not depend on the shared $\\tau$.

For an empirical nonlinear rate model, replace $W_\\rho$ with the **effective** matrix $GW_\\rho$, where $G$ contains measured input-output slopes at the operating point. With unequal time constants, use $J=T^{-1}(-I+GW_\\rho)$ and compute its eigenvalues directly. The notebook does not estimate $G$ or $T$.

Background: [Shao et al., 2025](https://arxiv.org/pdf/2411.06802) for the linear rate model and response, and [Oldenburg et al., 2024](https://www.nature.com/articles/s41593-023-01510-5.pdf) for operating-point gain in a nonlinear rate model."""),
        md("## Load the matrix and specify the model"),
        code("""from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from schur_core_script import load_mij_data, normalize_state_matrix, spectral_radius
from inhibitory_schur_modulation_script import ei_indices

MATRIX_PATH = Path("matrices/mij_matrix.csv")
NETLIST_PATH = Path("matrices/mij_netlist.csv")
TARGET_RHOS = (0.85, 0.95, 0.99, 1.00)
TAU = 1.0  # arbitrary model time unit, shared by all cell types
TOL = 1e-10

data = load_mij_data(MATRIX_PATH, NETLIST_PATH)
indices = ei_indices(data.ei)
e_idx, i_idx = indices["E"], indices["I"]
u_i = np.zeros(len(data.labels))
u_i[i_idx] = 1.0
raw_rho = spectral_radius(data.M)
raw_ee_abscissa = np.linalg.eigvals(data.M[np.ix_(e_idx, e_idx)]).real.max()
ee_boundary_target = raw_rho / raw_ee_abscissa
print(f"With self-connections: {len(data.labels)} cell types ({len(e_idx)} E, {len(i_idx)} I)")
print(f"Raw matrix spectral radius: {raw_rho:.6f}")
print(f"E-only Jacobian zero crossing at target rho = {ee_boundary_target:.6f}")"""),
        md("## Calculate continuous-time eigenvalues and responses"),
        code("""rows = []
cell_responses = pd.DataFrame({"inhibitory_cell_type": np.asarray(data.labels)[i_idx]})
for target in TARGET_RHOS:
    W, _ = normalize_state_matrix(data.M, method="spectral_radius", target=target)
    W_ee = W[np.ix_(e_idx, e_idx)]
    J_full = (W - np.eye(W.shape[0])) / TAU
    J_e = (W_ee - np.eye(len(e_idx))) / TAU
    eig_full = np.linalg.eigvals(J_full)
    eig_e = np.linalg.eigvals(J_e)
    a_full = float(eig_full.real.max())
    a_e = float(eig_e.real.max())
    if abs(a_full) < TOL:
        a_full = 0.0
    if abs(a_e) < TOL:
        a_e = 0.0
    full_stable = a_full < -TOL
    e_unstable = a_e > TOL
    record = {
        "target_rho_W": target,
        "achieved_rho_W": spectral_radius(W),
        "max_real_J_full": a_full,
        "max_real_J_E_only": a_e,
        "full_asymptotically_stable": full_stable,
        "E_only_unstable": e_unstable,
        "ISN_candidate": full_stable and e_unstable,
        "mean_I_response": np.nan,
        "median_I_response": np.nan,
        "negative_I_count": pd.NA,
        "paradoxical_population": pd.NA,
        "condition_I_minus_W": float(np.linalg.cond(np.eye(W.shape[0]) - W)),
    }
    column = f"rho_{target:.2f}"
    if full_stable:
        response = np.linalg.solve(np.eye(W.shape[0]) - W, u_i)
        record["mean_I_response"] = float(response[i_idx].mean())
        record["median_I_response"] = float(np.median(response[i_idx]))
        record["negative_I_count"] = int(np.count_nonzero(response[i_idx] < 0))
        record["paradoxical_population"] = bool(record["mean_I_response"] < 0)
        cell_responses[column] = response[i_idx]
    else:
        cell_responses[column] = np.nan
    rows.append(record)

summary = pd.DataFrame(rows)
assert np.allclose(summary["achieved_rho_W"], TARGET_RHOS, atol=TOL)
assert summary["full_asymptotically_stable"].tolist() == [True, True, True, False]
assert summary["ISN_candidate"].tolist() == [False, False, True, False]
display(summary.round(6))"""),
        md("""## Stability and broad inhibitory response

The zero line is the **continuous-time** stability boundary. The right panel shows the equilibrium response only where the full Jacobian is asymptotically stable. At $\\rho=1$, a $+1$ eigenvalue of $W$ yields a zero eigenvalue of $J$ and a singular $I-W$, so no unique stable equilibrium response is reported."""),
        code("""fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=140)
colors = {"full": "#21618C", "E": "#C04B55"}
axes[0].plot(summary["target_rho_W"], summary["max_real_J_full"], "o-", color=colors["full"], label="Full Jacobian")
axes[0].plot(summary["target_rho_W"], summary["max_real_J_E_only"], "s-", color=colors["E"], label="E-only Jacobian")
axes[0].axhline(0, color="black", linestyle="--", linewidth=1, label="Stability boundary")
axes[0].axvline(ee_boundary_target, color="0.5", linestyle=":", linewidth=1)
axes[0].set(xlabel="Target spectral radius of W", ylabel="Maximum real eigenvalue of J (1/model time)", title="Continuous-time stability")
axes[0].legend(fontsize=8)
axes[1].plot(summary["target_rho_W"], summary["mean_I_response"], "o-", color=colors["E"])
axes[1].axhline(0, color="black", linestyle="--", linewidth=1)
axes[1].set(xlabel="Target spectral radius of W", ylabel="Mean I response to unit I input", title="Broad I steady-state response")
for ax in axes:
    ax.set_xticks(TARGET_RHOS)
    ax.set_xticklabels([f"{value:.2f}" for value in TARGET_RHOS], rotation=45, ha="right")
    ax.grid(alpha=0.2)
fig.tight_layout()
plt.show()"""),
        md("""## Cell-type response detail

Each row represents one inhibitory **cell type** from the netlist. A negative value means that type's steady-state change opposes its direct positive input. The population mean can be negative even when most cell types remain positive."""),
        code("""cell_responses = cell_responses.sort_values("rho_0.99").reset_index(drop=True)
display(cell_responses.round(4))
print("Negative inhibitory cell types by target:", summary.set_index("target_rho_W")["negative_I_count"].to_dict())"""),
        md("""## Interpretation

- At target $\\rho=0.85$ and $0.95$, both the full and E-only Jacobians have negative leading real eigenvalues. Their mean inhibitory responses to broad I input are positive ($+0.626$ and $+0.371$).
- At $\\rho=0.99$, the full Jacobian's leading real eigenvalue is $-0.010$ while the E-only value is $+0.0315$. This is the only tested stable ISN candidate. Broad I input produces mean I response $-0.705$, though only **22 of 53** I cell types are negative (median $+0.239$).
- At $\\rho=1.00$, the full Jacobian is marginal. Because $W$ has eigenvalue $+1$, $I-W$ is singular and the stable equilibrium response is undefined.
- For this matrix and common-time-constant model, the spectral-radius boundary and Jacobian real-part boundary coincide. That is an **observed property of these eigenvalues**, not a general equivalence for signed matrices. Biological stability requires a justified operating point, neuronal slopes, and time constants; the strong response near $\\rho=1$ is sensitive to weight changes."""),
    ],
    metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
)


def main() -> None:
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
    shell = InteractiveShell.instance()
    count = 0
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        count += 1
        cell.execution_count = count
        figures_before = set(plt.get_fignums())
        with capture_output(stdout=True, stderr=True, display=True) as captured:
            result = shell.run_cell(cell.source, store_history=False)
        if captured.stdout:
            cell.outputs.append(nbf.v4.new_output("stream", name="stdout", text=captured.stdout))
        if captured.stderr:
            cell.outputs.append(nbf.v4.new_output("stream", name="stderr", text=captured.stderr))
        for output in captured.outputs:
            cell.outputs.append(nbf.v4.new_output("display_data", data=dict(output.data), metadata=dict(output.metadata or {})))
        for number in sorted(set(plt.get_fignums()) - figures_before):
            figure = plt.figure(number)
            buffer = io.BytesIO()
            figure.savefig(buffer, format="png", bbox_inches="tight")
            cell.outputs.append(nbf.v4.new_output("display_data", data={"image/png": base64.b64encode(buffer.getvalue()).decode("ascii")}, metadata={}))
            plt.close(figure)
        error = result.error_in_exec or result.error_before_exec
        if error:
            raise error
    nbf.validate(nb)
    nbf.write(nb, DEST)
    print(DEST)


if __name__ == "__main__":
    main()
