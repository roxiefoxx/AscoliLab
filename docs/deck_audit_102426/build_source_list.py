from pathlib import Path
import json,csv

ROOT=Path.cwd();OUT=Path(__file__).resolve().parent
slides=json.loads((OUT/'slides.json').read_text())
sources={
'QC':('motif_analysis/01_connectome_qc_and_motif_census.ipynb','Matrix/netlist QC and counts; saved outputs inspected.'),
'EE':('EE_backbone/ee_backbone_method_comparison.ipynb','Saved EC LI II Pyramidal Fan paths independently re-summed.'),
'MIN':('EE_backbone/ee_backbone_min_weight_method_comparison.ipynb','Main minimum-weight workflow and separately exported reversed-order contrast.'),
'FULL':('EE_backbone/full_matrix_method_comparison.ipynb','Full signed 85-type path comparison; saved seed paths independently checked.'),
'INH':('inhib_modulation/notebooks/02_inhibitory_modulation_analysis.ipynb','Exact image matches on slides 19–22, cells 13/19/23/25 (1-based). Saved target rho is 1.0.'),
'CENSUS':('C:/Users/ranic/Documents/GitHub/graph_subnetworks/motif_characterization.ipynb','Historical twin-node census and binary motif null. Saved binary null has 200 draws.'),
'WEIGHT':('motif_analysis/02_motif_enrichment_and_chain_signatures.ipynb','Current notebook points to class-share null and chain-signature outputs; some cells unexecuted. Checked underlying saved tables and helper definitions.'),
'ABLATE':('motif_analysis/triad_ablation_stability.ipynb','Actual motif-ablation notebook, distinct from inhibitory block removal. Matching external original also in graph_subnetworks.'),
'SCHUR':('schur_decomp/01_schur_eigenmodes.ipynb','Current corrected orientation notebook; saved run uses the raw matrix, not a stable normalized operator.'),
'COMPARE':('schur_decomp/02_schur_eigenmodes_compare.ipynb','Matched with/no-self comparison at rho=0.95; dominant overlap reproduced.'),
'MODES':('schur_decomp/03_schur_signal.ipynb','Normalized Schur mode/region summaries; CA1=26, CA3=15, DG=15.'),
'OLD':('schur_decomp/archive/eigenmode_analysis_mij_schur_norm.ipynb','Historical source candidate for old figures. Exact figure origin not recovered; do not treat this as an exact attribution.'),
'JAC':('jacobian_analysis/01_jacobian_construction.ipynb','Related continuous-time validation, not an exact source for the discrete-time plot on slide 42.'),
'GSN':('C:/Users/ranic/Documents/GitHub/graph_subnetworks/GSN_connectome_workflow.ipynb','Saved experiment output inspected; orbit signatures independently counted, neural networks not retrained.'),
}
mapping={
1:([], 'Title slide; no numerical source needed.'),
2:(['EE'], 'Also cite tarjan_reorder/weight_concentration.py and docs/WEIGHTS_VS_TOPOLOGY.md; this is a broad summary claim.'),
3:(['QC','COMPARE'], 'Correct 8 neuron types to 85. Raw rho confirmed. 1,570 excludes diagonal connections.'),
4:(['QC'], 'Also cite tarjan_reorder/weight_concentration.py for M vs W. Repeated matrix-count text appears copied from slide 3.'),
5:(['EE'], 'Method overview; distinguish exact algorithms from bounded/beam implementations.'),
6:(['EE'], 'Replace triad_enumeration.v3.ipynb footer. This is the E-only maximum-weight comparison.'),
7:(['MIN'], 'Minimum objective is coverage-first, then lowest weight; literal unconstrained minimum is the one-node path.'),
8:(['MIN'], 'One-node path belongs to reversed_order_contrast_paths.csv. Current main feedback-arc path has 22 nodes.'),
9:(['EE'], 'Numerical source is tarjan_reorder/weight_concentration.py and outputs/corrections_pass/weight_concentration.json, not the inhibitory notebook alone. 71.4% excludes diagonals.'),
10:(['FULL'], 'Full signed matrix method overview.'),
11:(['FULL'], '85-node feasible Hamiltonian incumbent verified; saved weight 3,051,213.673716. Time-limited, not proven optimal.'),
12:([], 'Only inherited footer/slide furniture found. No substantive result to cite.'),
13:([], 'Section divider.'),
14:(['INH'], 'Workflow matches; slide says rho=0.95 but saved notebook/figures use 1.0.'),
15:(['INH'], 'Scaling discussion with an unfinished figure placeholder.'),
16:(['INH'], 'Conceptual claim/author attribution needs a specific paper citation. Notebook is not sufficient evidence for attribution.'),
17:(['INH'], 'Block-removal values reproduce at rho=0.85. Correct Schur-complement formula and distinguish dominant real eigenvalue from spectral radius.'),
18:(['INH'], 'Screenshot block norms correspond to rho=1.0 (e.g. EI Frobenius=81.0784), not 0.95.'),
19:(['INH'], 'Exact embedded PNG match to cell 13. Saved graph reference is rho=1.0.'),
20:(['INH'], 'Exact embedded PNG match to cell 19. This is inhibitory motif-enrichment/removal, not the later full triad-class census.'),
21:(['INH'], 'Exact embedded PNG match to cell 23. Selection depends on criterion and variant; relabel Neumann.'),
22:(['INH'], 'Exact embedded PNG match to cell 25. Score is a custom heuristic, not a measured disinhibition rate.'),
23:([], 'Section divider.'),
24:(['WEIGHT'], 'Strength degeneracy reproduced; replace inherited inhibitory footer.'),
25:(['CENSUS','WEIGHT'], 'Combines two analyses: binary twin-node census and weighted chain/class-share null. 36.3% is weighted chain share, not triad abundance.'),
26:(['ABLATE','WEIGHT'], 'Title says motif ablation but body repeats slide 25. Replace repeated body with actual ablation results if retaining title.'),
27:([], 'Only inherited footer/slide furniture found.'),
28:([], 'Section divider.'),
29:(['SCHUR','COMPARE'], 'Condition number and overlap verified. Different normalization settings across the two notebooks.'),
30:(['SCHUR'], 'Conceptual eigenvalue explanation; distinguish continuous and discrete time.'),
31:(['SCHUR'], 'Replace old triad footer. Magnitude criterion applies in discrete time; real-part criterion applies in continuous time.'),
32:(['SCHUR','OLD'], '58 counts real modes plus complex conjugate pairs, not matrix dimension. 85 eigenvalues. Plot is raw/unnormalized.'),
33:(['SCHUR'], 'Current notebook establishes corrected left=input sensitivity, right=activity pattern for column dynamics A=M.T. Slide labels conflict.'),
34:(['SCHUR'], 'General dominant-mode source candidate; no numerical values or substantive plot found in extracted slide.'),
35:(['SCHUR','OLD'], 'Seven printed coefficients independently match normalized LEFT eigenvector of A=M.T, not the activity/Schur state vector.'),
36:(['SCHUR','OLD'], 'Left/right labels are consistent with A=M.T here, but verify historical figure orientation before reuse.'),
37:(['OLD','SCHUR'], 'Exact old mode-3 coefficient vector not recovered. Negative real components alone do not establish phase or empirical anticorrelation.'),
38:(['SCHUR','OLD'], 'Historical complex-mode figures; absolute sign depends on eigenvector phase. Disinhibition remains a hypothesis.'),
39:(['SCHUR','OLD'], 'Historical mode-3 figure family; exact image provenance unresolved.'),
40:(['SCHUR','COMPARE'], 'Repeats slide 29 content; same sources.'),
41:(['MODES','COMPARE'], 'Norm and region-mode counts verified. Embedded Schur heatmap not exactly matched to a saved output.'),
42:(['COMPARE','JAC'], 'Numbers independently reproduced for discrete A=M.T normalized to 0.95. Exact notebook containing this discrete contour not found. JAC uses continuous time.'),
43:(['GSN'], '30 vertex and 30 edge orbit features confirmed; original experiment uses twin-unrolled 156-instance graph at rho=0.9.'),
44:(['GSN'], 'Saved five-model statistics agree; 81 distinct signatures, including four tied pairs (8 types), not 81 uniquely distinguishable types.'),
45:(['SCHUR','COMPARE','JAC'], 'Proposed ODE/PDE extension, but body repeats the Schur work. No completed PDE result found.'),
46:([], 'Future-work slide; no completed result to cite.'),
}
rows=[]
for s in slides:
    keys,note=mapping[s['slide']];paths=[str(Path(sources[k][0]) if Path(sources[k][0]).is_absolute() else ROOT/sources[k][0]) for k in keys]
    footer='; '.join(sources[k][0].split('/')[-1] for k in keys if k!='OLD')
    if s['slide']==9:footer='weight_concentration.py; ee_backbone_method_comparison.ipynb'
    if s['slide']==42:footer='Discrete A, rho=0.95: independently recomputed; exact plot notebook unresolved'
    rows.append(dict(slide=s['slide'],title=s['text'].split('\n')[0],suggested_footer=footer,notebook_paths='; '.join(paths),validation_note=note))
with (OUT/'slide_notebook_sources.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
lines=['# Slide-by-slide notebook sources', '', 'Prepared 21 October 2026. This list leaves the original deck and notebooks unchanged. Cell numbers below are 1-based positions, not execution counts.', '', 'Exact image matching establishes provenance only for slides 19–22. Other mappings use notebook content, saved outputs, and independent calculations. Historical mode-3 and discrete pseudospectrum figure provenance remains unresolved.', '', '## Source key','']
for k,(path,note) in sources.items():
    p=Path(path) if Path(path).is_absolute() else ROOT/path
    assert p.exists(),p
    lines.append(f'- **{k}**: [{p.name}]({p.as_posix()}) — {note}')
lines+=['','## Slide references and footer text','','| Slide | Sources | Suggested footer / validation note |','|---|---|---|']
for row in rows:
    keys,note=mapping[row['slide']]
    lines.append(f"| {row['slide']} | {', '.join(keys) or 'None needed'} | `{row['suggested_footer']}`<br>{note} |" if keys else f"| {row['slide']} | None needed | {note} |")
(OUT/'notebook_sources.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print(f'Created {len(rows)} slide rows; verified {len(sources)} notebook paths.')
