# Notebook normalization update

Prepared 21 October 2026. **No notebook cells were executed.**

Scanned 88 AscoliLab notebooks plus the two previously referenced graph-subnetwork notebooks. Updated 55 notebooks (48 with code changes; the others already had a unit target and received the unexecuted-output notice).

## Changes

- Set connectivity spectral-radius targets to 1.0, including Jacobian connectivity gain and literal target arguments.
- Enabled spectral-radius normalization in Schur/linear-systems notebooks whose normalization control was previously none.
- Replaced the two EE inhibition notebooks’ quantile scaling and the inhibitory backbone workflow’s quantile scaling with explicit spectral-radius scaling.
- Set the graph-subnetwork experiment and structural/predictive ablation normalization to 1.0 at notebook level. Helper source files remain unchanged.
- Retained unrelated leak/damping alpha values, global coupling beta values, feature/Laplacian normalization, perturbation gains, and alternate normalization examples.
- Left raw path-optimization and census notebooks without connectivity normalization intact.
- Preserved every saved output, execution count, cell order, and notebook metadata. Added a notice that prior outputs/result narratives have not been recomputed.
- Updated the Jacobian assertion to allow a marginal mode within numerical tolerance instead of requiring strict decay at a unit target.

## Meaning of the new setting

For x[t+1] = W x[t], rho(W)=1 is a stability boundary. It permits a persistent homogeneous eigenmode; it does not guarantee convergence, and a driven fixed point (I-W)^-1 b is undefined when +1 is an eigenvalue. For J=W-I with unit leak, that mode has eigenvalue zero. No pseudoinverse, damping substitution, or alternate steady-state definition was introduced. Existing steady-state/infinite-horizon cells therefore require this mathematical qualification before a later run.

## Static verification

All edited files passed notebook JSON structure checks. Changed Python cells passed syntax parsing. Before/after checks verified that saved outputs and execution counts were preserved. No solver run, matrix computation, notebook import, or cell execution was performed for this update.

## Updated notebooks

| Notebook | Changed code cells (1-based) |
|---|---|
| [EE_backbone/_pre_sync_backup_20260905/ei_backbone_analysis.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/EE_backbone/_pre_sync_backup_20260905/ei_backbone_analysis.ipynb) | 10 |
| [EE_backbone/ei_backbone_analysis.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/EE_backbone/ei_backbone_analysis.ipynb) | 10 |
| [inhib_modulation/notebooks/01_inhibitory_modulation_backbone_workflow.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/inhib_modulation/notebooks/01_inhibitory_modulation_backbone_workflow.ipynb) | 12 |
| [inhib_modulation/notebooks/02_inhibitory_modulation_analysis.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/inhib_modulation/notebooks/02_inhibitory_modulation_analysis.ipynb) | Already unit target; notice only |
| [inhib_modulation/notebooks/inhibitory_modulation_analysis.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/inhib_modulation/notebooks/inhibitory_modulation_analysis.ipynb) | Already unit target; notice only |
| [jacobian_analysis/01_jacobian_construction.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/jacobian_analysis/01_jacobian_construction.ipynb) | 2, 27 |
| [jacobian_analysis/02_jacobian_schur_modes.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/jacobian_analysis/02_jacobian_schur_modes.ipynb) | 2 |
| [jacobian_analysis/03_jacobian_transient_amplification.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/jacobian_analysis/03_jacobian_transient_amplification.ipynb) | 2 |
| [jacobian_analysis/04_jacobian_ablation_tests.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/jacobian_analysis/04_jacobian_ablation_tests.ipynb) | 2 |
| [jacobian_analysis/05_jacobian_ei_block_fractures.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/jacobian_analysis/05_jacobian_ei_block_fractures.ipynb) | 2 |
| [jacobian_analysis/06_jacobian_compare_variants.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/jacobian_analysis/06_jacobian_compare_variants.ipynb) | 2 |
| [motif_analysis/triad_ablation_stability.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/motif_analysis/triad_ablation_stability.ipynb) | 2, 15 |
| [non-normal_matrices/analyses/mij_paper_replication.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/non-normal_matrices/analyses/mij_paper_replication.ipynb) | Already unit target; notice only |
| [notebook_templates/01_jacobian_construction.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/notebook_templates/01_jacobian_construction.ipynb) | 2, 27 |
| [notebook_templates/01_schur_eigenmodes.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/notebook_templates/01_schur_eigenmodes.ipynb) | 7 |
| [notebook_templates/02_inhibitory_modulation_analysis.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/notebook_templates/02_inhibitory_modulation_analysis.ipynb) | Already unit target; notice only |
| [notebook_templates/03_schur_signal.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/notebook_templates/03_schur_signal.ipynb) | 5 |
| [notebook_templates/07_inhibitory_modulation.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/notebook_templates/07_inhibitory_modulation.ipynb) | 3 |
| [notebook_templates/08_inhibitory_compare.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/notebook_templates/08_inhibitory_compare.ipynb) | 5 |
| [schur_decomp/01_schur_eigenmodes.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp/01_schur_eigenmodes.ipynb) | 7 |
| [schur_decomp/02_schur_eigenmodes_compare.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp/02_schur_eigenmodes_compare.ipynb) | 3 |
| [schur_decomp/03_schur_signal.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp/03_schur_signal.ipynb) | 5 |
| [schur_decomp/04_schur_signal_compare.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp/04_schur_signal_compare.ipynb) | 5 |
| [schur_decomp/05_schur_greedy_trees.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp/05_schur_greedy_trees.ipynb) | 5 |
| [schur_decomp/07_inhibitory_modulation.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp/07_inhibitory_modulation.ipynb) | 3 |
| [schur_decomp/08_inhibitory_compare.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp/08_inhibitory_compare.ipynb) | 5 |
| [schur_decomp/09_linear_systems.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp/09_linear_systems.ipynb) | 4 |
| [schur_decomp/10_linear_systems_compare.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp/10_linear_systems_compare.ipynb) | 5 |
| [schur_decomp/archive/eigenmode_analysis_mij_schur.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp/archive/eigenmode_analysis_mij_schur.ipynb) | 5 |
| [schur_decomp/archive/eigenmode_analysis_mij_schur_corrected_left_action.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp/archive/eigenmode_analysis_mij_schur_corrected_left_action.ipynb) | 5 |
| [schur_decomp/archive/eigenmode_analysis_mij_schur_norm.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp/archive/eigenmode_analysis_mij_schur_norm.ipynb) | 5 |
| [schur_decomp/archive/eigenmode_analysis_with_vs_no_self.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp/archive/eigenmode_analysis_with_vs_no_self.ipynb) | 2 |
| [schur_decomp/archive/individual_analyses/070826_mij_schur_noself.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp/archive/individual_analyses/070826_mij_schur_noself.ipynb) | 5 |
| [schur_decomp/archive/individual_analyses/070826_mij_schur_wself.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp/archive/individual_analyses/070826_mij_schur_wself.ipynb) | 5 |
| [schur_decomp/archive/inhibitory_schur_modulation.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp/archive/inhibitory_schur_modulation.ipynb) | 2 |
| [schur_decomp/archive/inhibitory_schur_modulation_with_vs_no_self.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp/archive/inhibitory_schur_modulation_with_vs_no_self.ipynb) | 4 |
| [schur_decomp/archive/schur_mode_greedy_trees.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp/archive/schur_mode_greedy_trees.ipynb) | 4 |
| [schur_decomp/archive/schur_modes_eda_draft.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp/archive/schur_modes_eda_draft.ipynb) | 4 |
| [schur_decomp/archive/schur_signal_propagation.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp/archive/schur_signal_propagation.ipynb) | 4 |
| [schur_decomp/archive/schur_signal_propagation_with_vs_no_self.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp/archive/schur_signal_propagation_with_vs_no_self.ipynb) | 4 |
| [schur_decomp/archive/unmasked_network_linear_systems_analysis.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp/archive/unmasked_network_linear_systems_analysis.ipynb) | 3 |
| [schur_decomp/archive/unmasked_network_linear_systems_with_vs_no_self.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp/archive/unmasked_network_linear_systems_with_vs_no_self.ipynb) | 4 |
| [schur_decomp/individual_analyses/070826_mij_schur_noself.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp/individual_analyses/070826_mij_schur_noself.ipynb) | 5 |
| [schur_decomp/individual_analyses/070826_mij_schur_wself.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp/individual_analyses/070826_mij_schur_wself.ipynb) | 5 |
| [schur_decomp/individual_analyses/BINF751_finalproject_2.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp/individual_analyses/BINF751_finalproject_2.ipynb) | 5 |
| [tarjan_reorder/01_matrix_reordering_paper_analysis.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/tarjan_reorder/01_matrix_reordering_paper_analysis.ipynb) | Already unit target; notice only |
| [tarjan_reorder/02_modified_tarjan_pathway_reconstruction.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/tarjan_reorder/02_modified_tarjan_pathway_reconstruction.ipynb) | Already unit target; notice only |
| [wij_analysis/02-1_inhibitory_modulation_analysis.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/wij_analysis/02-1_inhibitory_modulation_analysis.ipynb) | Already unit target; notice only |
| [wij_analysis/02-2_inhibitory_modulation.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/wij_analysis/02-2_inhibitory_modulation.ipynb) | 3 |
| [wij_analysis/02-3_inhibitory_compare.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/wij_analysis/02-3_inhibitory_compare.ipynb) | 5 |
| [wij_analysis/04-1_schur_eigenmodes.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/wij_analysis/04-1_schur_eigenmodes.ipynb) | 7 |
| [wij_analysis/04-2_schur_signal.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/wij_analysis/04-2_schur_signal.ipynb) | 5 |
| [wij_analysis/04-3_jacobian_construction.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/wij_analysis/04-3_jacobian_construction.ipynb) | 2, 27 |
| [C:/Users/ranic/Documents/GitHub/graph_subnetworks/GSN_connectome_workflow.ipynb](C:/Users/ranic/Documents/GitHub/graph_subnetworks/GSN_connectome_workflow.ipynb) | 2 |
| [C:/Users/ranic/Documents/GitHub/graph_subnetworks/triad_ablation_stability.ipynb](C:/Users/ranic/Documents/GitHub/graph_subnetworks/triad_ablation_stability.ipynb) | 2, 15 |
