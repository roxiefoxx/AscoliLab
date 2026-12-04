# Notebook orientation audit

Reviewed 10 November 2026: all 27 notebooks, the six active helper scripts, and the helper copies used by historical notebooks.

## Conclusion

The ten numbered notebooks use the correct cell-to-cell direction: raw `Mij[pre, post]` becomes the column-state operator `M[post, pre] = Mij.T`. This is supported by all 1,641 netlist edges, not just by axis labels. The stored Schur archive also uses the correct operator and labels.

The standard upper-triangular coupling map is correctly oriented with **sending modes in columns** and **receiving modes in rows**. An entry `T[i, j]` means **j → i**. Off-diagonal entries have `i < j`, so higher-index modes send to lower-index modes. With index zero at the top of a normal heatmap, this is **upward toward smaller indices**, not downward on the page. The first coordinate has no off-diagonal outputs; the last coordinate has no off-diagonal inputs. Neither statement makes a coordinate a unique biological source or sink.

## Equations and interpretation

```text
Cell input:        M @ e_pre = the presynaptic cell's outgoing raw row
Schur factors:    M = Q T Qᴴ
Schur projection: z = Qᴴ x
Schur update:     z_next[i] = sum_j T[i,j] z[j]
Right eigenpair:  M v = λ v
Left eigenpair:   wᴴ M = λ wᴴ
```

For example, `T = [[.1, 2, 0], [0, .2, 3], [0, 0, .3]]` sends coordinate **2 → 1 → 0**. Seeding coordinate 2 gives `[0, 3, .3]` after one step and a contribution of 6 at coordinate 0 after two steps. This is a direction-sensitive check; eigenvalues alone cannot detect a transpose because a matrix and its transpose share eigenvalues.

To display a cascade descending the page, list coordinates in reverse order. If both matrix axes use that upstream-first order, `P T Pᵀ` becomes **lower triangular**, with corresponding basis `Q Pᵀ`. Retaining an upper triangle with the same ascending row/column labels and claiming downward flow would reverse the interpretation.

`Q[:,j]` is a distributed state pattern. Its conjugate supplies the weights for Schur projection `z[j]`; an eigenvalue-matched left eigenvector is not generally that Schur projection. For a diagonalizable matrix, the source/readout side of an eigen-expansion is supplied by rows of `V⁻¹` (appropriately normalized left eigenvectors), while columns of `V` give the resulting state patterns. A right eigenvector's largest cell loading does not identify the strongest presynaptic driver.

The plotted `Re(T)` is an amplitude coupling, not an energy-transfer matrix. Purely imaginary couplings can disappear in that view. Squared modal amplitude obeys `|sum_j T[i,j] z[j]|²`, including cross terms; energy need not be conserved or move monotonically. Rephasing Schur vectors changes coupling signs/phases without changing the cell dynamics, so positive real modal coupling is not evidence of an excitatory synapse. Conjugate-pair grouping is a reporting convenience, not a replacement for tracing every original Schur index. Real Schur forms have 2×2 diagonal blocks; their internal subdiagonal entries are not an orientation error.

These factorization conventions agree with the official SciPy documentation for [Schur decomposition](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.schur.html) and [left/right eigenvectors](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.eig.html).

## Corrections made

1. **Invalid legacy Schur phase normalization:** four copies of `schur_analysis_utils_script.py` changed columns of Q without changing T. On the canonical raw matrix this produced a relative reconstruction error of about **1.44**. The correction applies `Q_new = Q D` and `T_new = Dᴴ T D` together. The modern `prepare_left_action_schur` path already disabled that faulty normalization and was not affected.
2. **Reversed legacy outgoing coupling:** `print_unique_schur_modes` read an incoming row segment and described it as downstream. It now reads the sending column `T[:j,j]` and prints the original source and receiver Schur indices explicitly.
3. **Missing transpose in the 72-cell project:** `BINF751_finalproject_2.ipynb` previously used the worksheet's source-row operator directly, despite downstream functions assuming `J[target,source]`. Its normalization input and raw motif fallback now transpose once. The available `matrices/archive/w_ij_gaa.xlsx`, sheet `72_wij`, supports the source-row convention: 906 of 1,151 overlapping netlist weights match directly versus 53 with reversed indices. The workbook is a different weight version, so this is evidence of direction, not full weight equality.
4. **No-self notebooks did not remove self-connections:** both `070826_mij_schur_noself.ipynb` copies now mask the diagonal before normalization. All four individual with/no-self notebooks locate the canonical raw matrix instead of a missing normalized CSV.
5. **Misleading interpretation:** removed the assertions that coordinate 0 initiates an upper-triangular column-state cascade, that the dominant right eigenvector proves an EC anatomical origin, and that positive Schur weights establish an excitatory anatomical loop. Added an orientation explanation to every notebook. The historical dominant-mode plot now computes actual eigenvectors instead of displaying a Schur vector as an eigenvector.
6. **Display and execution details:** coupling plot labels now explicitly state `j → i`, distinguish diagonal dynamics, and identify the color scale as `Re(T)` amplitude. Numbered notebooks 01 and 09 use the canonical matrix path. Fixed two obsolete historical imports and a malformed, indented Schur calculation cell in the archived normalized notebook.

## Notebook inventory

“Correct” below refers to orientation in the code and its supporting helper, not certification of every numerical or biological claim. All notebooks now contain the convention note.

| Notebook | Orientation review |
|---|---|
| `01_schur_eigenmodes.ipynb` | Correct transpose, true right/left eigenvectors, upper-triangle axes. Corrected misleading prose and clarified plot. |
| `02_schur_eigenmodes_compare.ipynb` | Correct transpose for both separately normalized variants and actual eigenvector comparison. |
| `03_schur_signal.ipynb` | Correct `Qᴴ x → T z → Q z`; propagation agrees with direct cell-state updates. |
| `04_schur_signal_compare.ipynb` | Same correct propagation convention for both variants. |
| `05_schur_greedy_trees.ipynb` | Correct archive orientation. Raw subnetworks deliberately retain `[pre,post]`; tree edges read source rows. |
| `06_schur_mode_case_studies.ipynb` | No decomposition; joins mode summaries from 03 and 05. Inherits their orientation. |
| `07_inhibitory_modulation.ipynb` | Correct `[post,pre]` blocks, perturbations, responses, and motif paths. |
| `08_inhibitory_compare.ipynb` | Same correct E/I convention for both variants. |
| `09_linear_systems.ipynb` | Correct matrix powers, sender-column scores, input/output transfer channels. Gramian axes correctly say state coordinates. |
| `10_linear_systems_compare.ipynb` | Correct normalized state matrices and sender/receiver summaries for both variants. |
| `individual_analyses/070826_mij_schur_wself.ipynb` | Correct transpose; repaired input path; preparation executed in regression check. |
| `individual_analyses/070826_mij_schur_noself.ipynb` | Correct transpose; repaired input path and missing diagonal removal; preparation executed. |
| `individual_analyses/BINF751_finalproject_2.ipynb` | Missing transpose corrected in normalization and motif fallback. Full execution remains limited by unrelated historical errors. |
| `archive/eigenmode_analysis_mij_schur.ipynb` | Transpose was present; phase normalization and downstream reporting corrected in helper, true dominant-eigenvector plot restored, reversed prose removed. |
| `archive/eigenmode_analysis_mij_schur_corrected_left_action.ipynb` | Correct transpose and coupling indices; misleading interpretation corrected. |
| `archive/eigenmode_analysis_mij_schur_norm.ipynb` | Correct explicit transpose, Schur/eig calculations and axes; malformed decomposition cell repaired; misleading interpretation corrected. |
| `archive/eigenmode_analysis_with_vs_no_self.ipynb` | Correct transpose in comparison helper. |
| `archive/individual_analyses/070826_mij_schur_wself.ipynb` | Correct transpose; repaired input path; preparation executed. |
| `archive/individual_analyses/070826_mij_schur_noself.ipynb` | Correct transpose; repaired input path and missing diagonal removal; preparation executed. |
| `archive/inhibitory_schur_modulation.ipynb` | Correct transpose and E/I source/receiver block interpretation. |
| `archive/inhibitory_schur_modulation_with_vs_no_self.ipynb` | Same correct E/I orientation for both variants. |
| `archive/schur_mode_greedy_trees.ipynb` | Correct state transpose and raw source-row subnetwork edges. |
| `archive/schur_modes_eda_draft.ipynb` | Correct propagation-helper convention; obsolete import names repaired. |
| `archive/schur_signal_propagation.ipynb` | Correct state transpose and Schur propagation. |
| `archive/schur_signal_propagation_with_vs_no_self.ipynb` | Same correct propagation convention for both variants. |
| `archive/unmasked_network_linear_systems_analysis.ipynb` | Correct transpose, path labels, and transfer axes. |
| `archive/unmasked_network_linear_systems_with_vs_no_self.ipynb` | Correct comparison-helper state orientation. |

E/I naming deserves care: `block_view()['EI']` means **E source → I receiver**, hence rows I and columns E. The textbook block subscript convention is row-first instead. The active Schur-complement function uses `M_E_from_I` and `M_I_from_E` to avoid that ambiguity, and multiplies them in the correct order.

## Validation and limitations

Run `python -m unittest discover -s tests -v` with NumPy, SciPy, pandas, matplotlib, seaborn, and openpyxl available.

- All 1,641 canonical netlist weights map to the stated directed cells; the full pivoted matrix, including absent edges, matches the CSV.
- Every presynaptic unit impulse returns the corresponding outgoing raw row.
- The main normalized complex Schur reconstruction has relative error **5.05 × 10⁻¹⁵**, with exactly zero strict lower triangle.
- Both with/no-self variants satisfy right and left eigenvector identities.
- Phase normalization in all four helper copies preserves reconstruction and makes dominant Schur-vector pivots real and nonnegative.
- Asymmetric synthetic-chain checks catch transposed edges, reversed path labels, and reversed upper-triangle reading.
- Cell-space dynamics and Schur-space propagation agree through five steps for two cell inputs.
- The existing saved Schur archive has canonical labels and the correctly oriented matrix normalized to 0.95; reconstruction error is **3.32 × 10⁻¹⁵**.
- The four individual preparation paths execute and distinguish zero versus nonzero diagonals.
- All 27 notebook code-cell sources parse after the historical syntax repair. Parsing does not certify runtime execution.
- All **12 regression tests pass**, including the distinct archived loading implementations.
- Notebooks **01 and 02 were executed cell by cell through IPython**, and their outputs were saved. The refreshed [coupling map](orientation_coupling_map.png) was visually inspected. The separate Jupyter-kernel launch did not complete and was stopped; the successful execution used the installed Python/IPython environment directly.

Outputs were cleared in notebooks whose code changed so old figures do not masquerade as results of corrected code; 01 and 02 were subsequently refreshed. Other stored outputs and external CSV reports have not been regenerated by this audit. In particular, the 72-cell notebook still has pre-existing `Arue`, `.A`, metadata-name, and input-location errors; only its orientation and isolated normalization calculation were repaired and tested. Historical notebooks also retain working-directory assumptions. No biological findings should be inferred from old reversed-operator eigenvector rankings.
