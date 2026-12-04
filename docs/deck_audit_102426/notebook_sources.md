# Slide-by-slide notebook sources

Prepared 21 October 2026. This list leaves the original deck and notebooks unchanged. Cell numbers below are 1-based positions, not execution counts.

Exact image matching establishes provenance only for slides 19–22. Other mappings use notebook content, saved outputs, and independent calculations. Historical mode-3 and discrete pseudospectrum figure provenance remains unresolved.

## Source key

- **QC**: [01_connectome_qc_and_motif_census.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/motif_analysis/01_connectome_qc_and_motif_census.ipynb) — Matrix/netlist QC and counts; saved outputs inspected.
- **EE**: [ee_backbone_method_comparison.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/EE_backbone/ee_backbone_method_comparison.ipynb) — Saved EC LI II Pyramidal Fan paths independently re-summed.
- **MIN**: [ee_backbone_min_weight_method_comparison.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/EE_backbone/ee_backbone_min_weight_method_comparison.ipynb) — Main minimum-weight workflow and separately exported reversed-order contrast.
- **FULL**: [full_matrix_method_comparison.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/EE_backbone/full_matrix_method_comparison.ipynb) — Full signed 85-type path comparison; saved seed paths independently checked.
- **INH**: [02_inhibitory_modulation_analysis.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/inhib_modulation/notebooks/02_inhibitory_modulation_analysis.ipynb) — Exact image matches on slides 19–22, cells 13/19/23/25 (1-based). Saved target rho is 1.0.
- **CENSUS**: [motif_characterization.ipynb](C:/Users/ranic/Documents/GitHub/graph_subnetworks/motif_characterization.ipynb) — Historical twin-node census and binary motif null. Saved binary null has 200 draws.
- **WEIGHT**: [02_motif_enrichment_and_chain_signatures.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/motif_analysis/02_motif_enrichment_and_chain_signatures.ipynb) — Current notebook points to class-share null and chain-signature outputs; some cells unexecuted. Checked underlying saved tables and helper definitions.
- **ABLATE**: [triad_ablation_stability.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/motif_analysis/triad_ablation_stability.ipynb) — Actual motif-ablation notebook, distinct from inhibitory block removal. Matching external original also in graph_subnetworks.
- **SCHUR**: [01_schur_eigenmodes.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp/01_schur_eigenmodes.ipynb) — Current corrected orientation notebook; saved run uses the raw matrix, not a stable normalized operator.
- **COMPARE**: [02_schur_eigenmodes_compare.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp/02_schur_eigenmodes_compare.ipynb) — Matched with/no-self comparison at rho=0.95; dominant overlap reproduced.
- **MODES**: [03_schur_signal.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp/03_schur_signal.ipynb) — Normalized Schur mode/region summaries; CA1=26, CA3=15, DG=15.
- **OLD**: [eigenmode_analysis_mij_schur_norm.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp/archive/eigenmode_analysis_mij_schur_norm.ipynb) — Historical source candidate for old figures. Exact figure origin not recovered; do not treat this as an exact attribution.
- **JAC**: [01_jacobian_construction.ipynb](C:/Users/ranic/Documents/GitHub/AscoliLab/jacobian_analysis/01_jacobian_construction.ipynb) — Related continuous-time validation, not an exact source for the discrete-time plot on slide 42.
- **GSN**: [GSN_connectome_workflow.ipynb](C:/Users/ranic/Documents/GitHub/graph_subnetworks/GSN_connectome_workflow.ipynb) — Saved experiment output inspected; orbit signatures independently counted, neural networks not retrained.

## Slide references and footer text

| Slide | Sources | Suggested footer / validation note |
|---|---|---|
| 1 | None needed | Title slide; no numerical source needed. |
| 2 | EE | `ee_backbone_method_comparison.ipynb`<br>Also cite tarjan_reorder/weight_concentration.py and docs/WEIGHTS_VS_TOPOLOGY.md; this is a broad summary claim. |
| 3 | QC, COMPARE | `01_connectome_qc_and_motif_census.ipynb; 02_schur_eigenmodes_compare.ipynb`<br>Correct 8 neuron types to 85. Raw rho confirmed. 1,570 excludes diagonal connections. |
| 4 | QC | `01_connectome_qc_and_motif_census.ipynb`<br>Also cite tarjan_reorder/weight_concentration.py for M vs W. Repeated matrix-count text appears copied from slide 3. |
| 5 | EE | `ee_backbone_method_comparison.ipynb`<br>Method overview; distinguish exact algorithms from bounded/beam implementations. |
| 6 | EE | `ee_backbone_method_comparison.ipynb`<br>Replace triad_enumeration.v3.ipynb footer. This is the E-only maximum-weight comparison. |
| 7 | MIN | `ee_backbone_min_weight_method_comparison.ipynb`<br>Minimum objective is coverage-first, then lowest weight; literal unconstrained minimum is the one-node path. |
| 8 | MIN | `ee_backbone_min_weight_method_comparison.ipynb`<br>One-node path belongs to reversed_order_contrast_paths.csv. Current main feedback-arc path has 22 nodes. |
| 9 | EE | `weight_concentration.py; ee_backbone_method_comparison.ipynb`<br>Numerical source is tarjan_reorder/weight_concentration.py and outputs/corrections_pass/weight_concentration.json, not the inhibitory notebook alone. 71.4% excludes diagonals. |
| 10 | FULL | `full_matrix_method_comparison.ipynb`<br>Full signed matrix method overview. |
| 11 | FULL | `full_matrix_method_comparison.ipynb`<br>85-node feasible Hamiltonian incumbent verified; saved weight 3,051,213.673716. Time-limited, not proven optimal. |
| 12 | None needed | Only inherited footer/slide furniture found. No substantive result to cite. |
| 13 | None needed | Section divider. |
| 14 | INH | `02_inhibitory_modulation_analysis.ipynb`<br>Workflow matches; slide says rho=0.95 but saved notebook/figures use 1.0. |
| 15 | INH | `02_inhibitory_modulation_analysis.ipynb`<br>Scaling discussion with an unfinished figure placeholder. |
| 16 | INH | `02_inhibitory_modulation_analysis.ipynb`<br>Conceptual claim/author attribution needs a specific paper citation. Notebook is not sufficient evidence for attribution. |
| 17 | INH | `02_inhibitory_modulation_analysis.ipynb`<br>Block-removal values reproduce at rho=0.85. Correct Schur-complement formula and distinguish dominant real eigenvalue from spectral radius. |
| 18 | INH | `02_inhibitory_modulation_analysis.ipynb`<br>Screenshot block norms correspond to rho=1.0 (e.g. EI Frobenius=81.0784), not 0.95. |
| 19 | INH | `02_inhibitory_modulation_analysis.ipynb`<br>Exact embedded PNG match to cell 13. Saved graph reference is rho=1.0. |
| 20 | INH | `02_inhibitory_modulation_analysis.ipynb`<br>Exact embedded PNG match to cell 19. This is inhibitory motif-enrichment/removal, not the later full triad-class census. |
| 21 | INH | `02_inhibitory_modulation_analysis.ipynb`<br>Exact embedded PNG match to cell 23. Selection depends on criterion and variant; relabel Neumann. |
| 22 | INH | `02_inhibitory_modulation_analysis.ipynb`<br>Exact embedded PNG match to cell 25. Score is a custom heuristic, not a measured disinhibition rate. |
| 23 | None needed | Section divider. |
| 24 | WEIGHT | `02_motif_enrichment_and_chain_signatures.ipynb`<br>Strength degeneracy reproduced; replace inherited inhibitory footer. |
| 25 | CENSUS, WEIGHT | `motif_characterization.ipynb; 02_motif_enrichment_and_chain_signatures.ipynb`<br>Combines two analyses: binary twin-node census and weighted chain/class-share null. 36.3% is weighted chain share, not triad abundance. |
| 26 | ABLATE, WEIGHT | `triad_ablation_stability.ipynb; 02_motif_enrichment_and_chain_signatures.ipynb`<br>Title says motif ablation but body repeats slide 25. Replace repeated body with actual ablation results if retaining title. |
| 27 | None needed | Only inherited footer/slide furniture found. |
| 28 | None needed | Section divider. |
| 29 | SCHUR, COMPARE | `01_schur_eigenmodes.ipynb; 02_schur_eigenmodes_compare.ipynb`<br>Condition number and overlap verified. Different normalization settings across the two notebooks. |
| 30 | SCHUR | `01_schur_eigenmodes.ipynb`<br>Conceptual eigenvalue explanation; distinguish continuous and discrete time. |
| 31 | SCHUR | `01_schur_eigenmodes.ipynb`<br>Replace old triad footer. Magnitude criterion applies in discrete time; real-part criterion applies in continuous time. |
| 32 | SCHUR, OLD | `01_schur_eigenmodes.ipynb`<br>58 counts real modes plus complex conjugate pairs, not matrix dimension. 85 eigenvalues. Plot is raw/unnormalized. |
| 33 | SCHUR | `01_schur_eigenmodes.ipynb`<br>Current notebook establishes corrected left=input sensitivity, right=activity pattern for column dynamics A=M.T. Slide labels conflict. |
| 34 | SCHUR | `01_schur_eigenmodes.ipynb`<br>General dominant-mode source candidate; no numerical values or substantive plot found in extracted slide. |
| 35 | SCHUR, OLD | `01_schur_eigenmodes.ipynb`<br>Seven printed coefficients independently match normalized LEFT eigenvector of A=M.T, not the activity/Schur state vector. |
| 36 | SCHUR, OLD | `01_schur_eigenmodes.ipynb`<br>Left/right labels are consistent with A=M.T here, but verify historical figure orientation before reuse. |
| 37 | OLD, SCHUR | `01_schur_eigenmodes.ipynb`<br>Exact old mode-3 coefficient vector not recovered. Negative real components alone do not establish phase or empirical anticorrelation. |
| 38 | SCHUR, OLD | `01_schur_eigenmodes.ipynb`<br>Historical complex-mode figures; absolute sign depends on eigenvector phase. Disinhibition remains a hypothesis. |
| 39 | SCHUR, OLD | `01_schur_eigenmodes.ipynb`<br>Historical mode-3 figure family; exact image provenance unresolved. |
| 40 | SCHUR, COMPARE | `01_schur_eigenmodes.ipynb; 02_schur_eigenmodes_compare.ipynb`<br>Repeats slide 29 content; same sources. |
| 41 | MODES, COMPARE | `03_schur_signal.ipynb; 02_schur_eigenmodes_compare.ipynb`<br>Norm and region-mode counts verified. Embedded Schur heatmap not exactly matched to a saved output. |
| 42 | COMPARE, JAC | `Discrete A, rho=0.95: independently recomputed; exact plot notebook unresolved`<br>Numbers independently reproduced for discrete A=M.T normalized to 0.95. Exact notebook containing this discrete contour not found. JAC uses continuous time. |
| 43 | GSN | `GSN_connectome_workflow.ipynb`<br>30 vertex and 30 edge orbit features confirmed; original experiment uses twin-unrolled 156-instance graph at rho=0.9. |
| 44 | GSN | `GSN_connectome_workflow.ipynb`<br>Saved five-model statistics agree; 81 distinct signatures, including four tied pairs (8 types), not 81 uniquely distinguishable types. |
| 45 | SCHUR, COMPARE, JAC | `01_schur_eigenmodes.ipynb; 02_schur_eigenmodes_compare.ipynb; 01_jacobian_construction.ipynb`<br>Proposed ODE/PDE extension, but body repeats the Schur work. No completed PDE result found. |
| 46 | None needed | Future-work slide; no completed result to cite. |
