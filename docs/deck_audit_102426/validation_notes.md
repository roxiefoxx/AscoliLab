# Deck validation and notebook provenance

**Needs revision. Review completeness: Partial.** Reviewed all 46 slides' text and relationships, selected embedded figures, saved notebook code/output, and selected underlying matrices/tables. The original PowerPoint and research notebooks are unchanged. The requested reference list is complete by slide, with unresolved historical provenance marked explicitly.

Use the [slide-by-slide notebook list](notebook_sources.md) for suggested footer text and clickable notebook locations, or the [CSV list](slide_notebook_sources.csv) for copying into another application.

## Most consequential corrections

1. **Slides 14–21 mix three normalization settings.** The exact saved figures on slides 19–22 come from `inhib_modulation/notebooks/02_inhibitory_modulation_analysis.ipynb` at **TARGET_RHO = 1.0**. Slide 14 says 0.95, while slide 17's block-removal values reproduce at **0.85**. The block-norm screenshot on slide 18 also matches 1.0. **Proposed fix:** state the actual setting beside each result, or regenerate this section at one chosen scale. Do not merely change all labels to 0.95 while retaining the existing numbers.

2. **Slide 11's path weight does not match the saved EC seed result.** The saved Hamiltonian path visits 85 distinct types, uses 84 existing transitions, and sums independently to **3,051,213.673716**, rather than **3,051,313.05**. Its status is “Feasible incumbent; Time limit reached,” with `hamiltonian_proven_optimal=False`. **Proposed wording:** “A feasible Hamiltonian path visits all 85 types, with signed weight 3,051,213.67; optimality was not certified.” This describes the inspected saved run. A different historical run could explain the deck value, but no matching path was recovered.

3. **Slide 8 presents the reversed-order contrast as the main minimum-weight result.** In the current notebook, the reversed ordering is deliberately exported separately and excluded from the main comparison. It places EC LI II Pyramidal Fan at the end and produces the stated one-node path. The main feedback-arc path from that seed visits **22 types**, weight **84,334.843487**. Beam/DP paths visit **32 types**, weight **16,800.579167**, without a global optimality certificate. **Proposed fix:** label the existing slide “Reversed-order directional contrast,” or replace it with the main result. Explain the coverage-first objective.

4. **Slides 33–39 conflate input sensitivity, state patterns, and Schur coordinates.** For column dynamics `x[t+1] = A x[t]` with `A = M_stored.T`, the right eigenvector is the activity pattern and the left eigenvector describes input sensitivity. Slide 35's seven numbers reproduce, to the shown precision, the **left** eigenvector: 0.934741, 0.297795, 0.178415, 0.052790, 0.030123, 0.024183, 0.022557. They do not describe the dominant state pattern. The corrected right pattern instead has the largest magnitudes on MEC LIII Superficial Multipolar Interneuron (0.670392), CA1 Trilaminar (0.492789), and CA1 Perforant Path Associated QuadD (0.287424). **Proposed fix:** relabel the table “Dominant-mode input sensitivity,” and regenerate old mode figures under an explicit orientation. The precise original mode-3 Schur vector was not recovered.

5. **Slide 17's effective-operator formula does not give its stated result at z=1.** At rho=0.85, `EE + EI (I-II)^-1 IE` has spectral radius **0.854640** with self connections and **0.869932** without, rather than 0.850 in both. The reported 0.850 is recovered by evaluating `EE + EI (z I-II)^-1 IE` at **z = lambda_dominant = 0.85**. This agreement follows from eliminating the I variables in the eigenvalue equation. **Proposed fix:** show the eigenvalue-dependent formula and evaluation point. In these formulas, blocks use the receiver-by-source convention.

6. **The motif and GSN slides need narrower claims.** The 36.3% figure is a share of **two-edge chain weight**, where each simple directed chain receives `abs(w1)+abs(w2)`; it is not the proportion of three-node triads. Slide 44's “81/85 types with a distinct signature” means **81 distinct signatures among 85 types**, with four tied pairs covering eight types. Thus **77 types are individually unique**, not 81. The saved model means support an improvement in prediction error, but do not directly measure calibration or establish that edge orbits outperform vertex orbits reliably across splits. **Proposed fix:** report the means and spread as preliminary results, retain the constant-edge-attribute experiment, and avoid a theorem-based empirical ranking claim.

## Numerical checks

“Recomputed” means calculated independently from the selected inputs without invoking the notebook's analysis helper. “Saved-output agreement” is weaker: it checks the artifact against retained outputs, not a fresh experiment.

| Slides | Deck claim | Result and validation level |
|---|---|---|
| 3–4 | 8 neuron types; 32 E, 53 I | **85 types**, 32 E and 53 I. Correct the leading 8 to 85. Recomputed from signed rows and checked against metadata. |
| 3–4 | 1,570 edges, density 0.22 | **1,570 off-diagonal edges**, density **0.219887955** over 85×84 possible off-diagonal pairs. Including within-type diagonal couplings gives **1,641** entries. Recomputed. |
| 3–4 | 71 nonzero diagonal entries | **71**, recomputed. These are within-type couplings, not evidence of single-cell autapses. |
| 3–4 | Raw spectral radius 26,213 | **26,213.130121**, recomputed with self connections. No-self raw radius is **14,837.865933**. |
| 6 | E-only method findings | Seven saved EC-seed paths were independently re-summed and checked for repeated types/missing transitions. Arithmetic agrees. Branch-and-bound hit a node limit; DP used beam width 5,000. Do not infer exactness from algorithm-family names. |
| 8 | Minimum ordering leaves only the seed | True for the **reversed contrast**. False as a description of the current main result; see correction 3. |
| 9 | Median E output to I ≈71.4% | **71.376483%**, excluding diagonal couplings. Including the diagonal yields **70.627293%**. Recomputed. This is a median across E types, not the pooled network share. |
| 9 | DG Granule output to I =91.6% | **91.587982%**, recomputed. |
| 9 | DG Granule→DG AIPRIM is ≈955× DG Granule→CA3 Pyramidal | **954.804355×** = 224,249.463680 / 234.864308, recomputed. This compares edge weights, not path counts. |
| 9 | DG AIPRIM's most negative output is itself | Confirmed from the raw matrix. |
| 11 | Hamiltonian visits 85; weight 3,051,313.05 | **85 unique types confirmed; saved weight 3,051,213.67.** All 84 transitions exist. Feasible time-limited incumbent. |
| 17 | Block removal from 0.85 gives EE 0.063, II 0.844, cross 0.886/0.996 | Recomputed dominant **real eigenvalues**: with-self EE **0.063181**, II **0.843647**, cross **0.885639**; no-self EE **0.099408**, II **0.837691**, cross **0.995897**. These values are not all spectral radii: with-self EE removal has radius **0.311956**, despite max real part 0.063181. |
| 17 | Effective E radius returns to 0.850 | Confirmed **only at z=0.85**, not at z=1 in the displayed formula. |
| 17 | E→I block ≈900× I→E | Frobenius-norm ratio **911.812556×**, recomputed. Specify the norm and direction. |
| 18–20 | Block tables/removal figures | Source and baseline confirmed. Exact PNG provenance for slides 19–20; the source uses rho=1.0. At this scale, with-self block removal gives EE **0.074330**, II **0.992526**, cross **1.041928**. |
| 21 | Two inhibitory nodes most effective; longer chains contribute little | Too broad. Saved selected I-I orders differ by rule: with-self contribution-decay **1**, cumulative-energy **0**, spectral-radius **2**, null-significance **12**; no-self **1, 0, 1, 0** respectively. Clarify which order definition/rule supports the sentence. Do not treat optimal approximation depth as causal efficacy. |
| 22 | Disinhibition ranking | Exact PNG and formula source confirmed. Custom score depends on arbitrary multiplicative factors and the selected normalization. No independent biological validation established. |
| 24–25 | Weighted participation collapses to strength | Recomputed identity: participation = **(n−3)×strength + total undirected weight**, with strength defined as absolute in-strength plus absolute out-strength on the zero-diagonal matrix. Maximum relative residual **2.69×10^-15**. |
| 25–26 | 18,572 cross-type +1,941 within-type triads | **18,572 +1,941 =20,513**, independently enumerated. Within-type figure is deduplicated type multisets after twin unrolling. It is not 1,941 individual-neuron motifs. |
| 25–26 | EII carries 36.3% | **36.305751%** of summed simple-chain weight, recomputed. All extra edges among the three nodes are allowed; this is not an induced-open-chain-only census. |
| 25–26 | DG overrepresented in 120D and 300, depleted in 201 | Saved weighted class-share outputs: z=**+6.285974**, **+6.407244**, **−6.054557**. Recalculation from retained observed share/null mean/null SD agrees. Null ensemble itself was not redrawn. |
| 25–26 | Degree/dyad-preserving null n=100 | Correct for the weighted class-share/chain null (`seed=11`). The historical **binary census null** in `motif_characterization.ipynb` used **200** draws. Do not give both analyses one n=100 caption. |
| 25–26 | Weighted ES rank correlation ≥0.998 at alpha=1 | Exact trimer scoring experiment was not recovered/re-executed. The separate node-level strength identity is verified, but does not by itself prove this numerical correlation threshold. Keep this as historical/unverified or remove the precise bound. |
| 29, 40, 45 | Eigenvector condition number 9.9×10^4 | **99,205.987133** for the with-self operator; independently reproduced. No-self is **29,057.273464**. |
| 29, 40, 45 | Dominant vector overlap 0.901 | **0.901179863**, independently reproduced after consistent orientation and unit normalization. |
| 32 | 58 unique modes | Saved notebook groups complex conjugates: **31 real eigenvalues +27 conjugate pairs =58 displayed units**, totaling **85 eigenvalues**. Recomputed 54 nonreal eigenvalues. Specify this grouping. |
| 35 | Listed Schur/state coefficients | All seven reproduce the **left input-sensitivity eigenvector** up to a common sign; incorrect state-vector interpretation. |
| 37 | Mode-3 coefficients and anticorrelation | Exact historical vector/Schur ordering not recovered. Signs of real parts do not prove phase or observed anticorrelation. The chart itself shows a complex raw eigenvalue around **780.4868+8551.5957i**, so its text “eigenvalue close to 0” is inconsistent with the displayed raw scale. |
| 41 | ≈61× one-step gain, rho=0.95 | **60.870052×**, recomputed as the largest singular value of the with-self operator. No-self is **107.534680×** at its independently matched normalization. |
| 41 | ≈100% Henrici departure | **99.987617%** of the with-self operator's Frobenius norm, recomputed. This is a norm ratio, not a percentage of variance/energy; squaring gives the corresponding squared-norm fraction. |
| 41 | CA1 dominates 26 modes; CA3 and DG 15 each | Saved per-mode/region summaries agree: **26, 15, 15** across 85 mode entries. Basis/selection-dependent anatomy; this is not a unique count of affected neurons. |
| 42 | Boundary perturbation epsilon=0.0027 | At z=1, smallest singular value of I−A is **0.002730965** for rho(A)=0.95. This proves contact at that perturbation size at **z=1**. A global minimum over every unit-circle angle was not exhaustively optimized. |
| 42 | Kreiss lower bound ≈18.6 | **18.593617** from an independent positive-real-axis grid outside the unit circle. A valid sampled lower bound, not a certified global maximizer. |
| 42 | Normal crossing epsilon=0.05, ≈18× larger | **0.05 /0.002730965 =18.30855×** for a normal surrogate with the same spectrum, since a real eigenvalue is at 0.95. Reproduced. |
| 43–44 | 30 vertex and 30 edge orbit features | Saved source confirms both; independent directed-triad vertex-orbit construction finds **30** columns. |
| 44 | 81/85 distinct signatures | Independently reproduced **81 signatures**, for both collapsed and twin-unrolled graphs. There are four tied pairs covering eight types, hence **77 singleton types**. |
| 44 | Spearman ≈0.72; SD range 0.23–0.94 | Saved outputs agree approximately. Exact Spearman means are **0.706, 0.735, 0.732, 0.715, 0.734**. The SD range **0.230–0.941** refers to **R²**, not Spearman. No neural-network retraining performed. |

## Model-output details for slides 43–44

| Model | Saved test R², mean ± SD | Saved Spearman, mean ± SD |
|---|---|---|
| MLP, base only | 0.209 ±0.528 | 0.706 ±0.120 |
| MLP, base + orbits | 0.437 ±0.420 | 0.735 ±0.163 |
| MPNN | 0.218 ±0.941 | 0.732 ±0.080 |
| GSN-v | 0.436 ±0.294 | 0.715 ±0.099 |
| GSN-e | 0.568 ±0.230 | 0.734 ±0.130 |

The original notebook uses 10 type-grouped splits on a 156-instance graph after twin unrolling, normalized to rho=0.90. Grouping prevents twins crossing train/test. The full graph and edge weights are visible to the transductive model. This is a held-out-type prediction task on one known graph, not evidence of transfer to new connectomes. Global feature standardization is consistent with a declared transductive setting, but target centering/scaling also uses all targets, including held-out types. For a cleaner held-out-target evaluation, fit target transforms on training types only. Paired per-split results would be needed to establish a reliable difference between the GSN-e and GSN-v means.

## Additional notebook and interpretation problems

- **The Jacobian notebook's normal surrogate does not preserve its claimed spectrum.** In cell 14, `J_normal = np.real(np.diag(eigvals))` discards imaginary parts. The independently checked Jacobian has **54 nonreal eigenvalues**, with maximum imaginary magnitude **0.309922**. Use a complex diagonal matrix of the original eigenvalues, or real 2×2 blocks for each conjugate pair. The spectral abscissa and no-amplification bound can remain the same, but “identical spectrum” is false for the stored code. This notebook is a related continuous-time reference, not proof of the exact discrete contour source on slide 42.
- **The current Schur foundation notebook runs the raw matrix.** Its saved final transient cell reports rho≈26,213 and enormous growth by k=50. Those outputs are not a stable normalized transient experiment. Use the explicit rho=0.95 comparison/propagation notebook for stable-dynamics claims.
- **Slide 35's stability explanation needs revision.** Being on the spectral-radius boundary of a matrix does not imply persistence. At normalized rho=0.95, even a dominant mode decays. In discrete time indefinite persistence needs modulus 1 (with further qualifications for defective modes). Positive vector entries alone say nothing about temporal growth.
- **Slides 30–31 mix criteria.** Discrete-time asymptotic stability requires all eigenvalue moduli <1; continuous-time stability requires all real parts <0. Smaller discrete-time modulus means faster decay per step. Do not use “large modulus means faster growth/decay” without specifying which regime.
- **Negative modal coordinates are relative signs, not inhibitory cell identity or causal suppression.** A real eigenvector can be multiplied by −1 without changing the mode. Complex vectors admit any common phase rotation. Relative phases can be meaningful after fixing a convention, but empirical anticorrelation/disinhibition needs additional dynamical evidence.
- **Slides 12, 15–16, 26–27 and 45 contain inherited footers, placeholders, duplicated body content, or a heading/body mismatch.** A notebook footer does not make unfinished content a completed result. Slide 26 should either show the actual ablation results or retain a motif-enrichment title.
- **The Sejnowski attribution on slide 16 and literature claims on the extension slides were not checked against external papers.** No precise paper was supplied for the Sejnowski sentence. Add the specific publication separately from the notebook citation.

## Scope, evidence, and reproducibility

Read the [independent calculation record](independent_checks.json) for full precision and the checked EC-seed paths. The calculations used the signed 85×85 `schur_decomp/matrices/mij_matrix.csv`; matrix/netlist disagreement was at most **3.64×10^-12**, with **zero duplicate pre/post pairs**, finite entries, unique labels, and matching row/column order. The path sums also agree with independently selected input entries. The checking script does not modify source data or notebook outputs.

Exact decoded-PNG matches identify slides **19, 20, 21, 22** with notebook cells **13, 19, 23, 25**, respectively. Identical copies exist in `notebook_templates` and `wij_analysis`, so pixel equality establishes the source family, not which copy was historically opened. Cite the active `inhib_modulation/notebooks` copy. Other figure origins are inferred, with historical candidates explicitly marked in the source list.

Limitations: no full PowerPoint rendering/layout review; embedded figures were inspected separately. No solver optimization reruns, neural-network retraining, full null-ensemble redraw, or complete historical mode-3 reconstruction. Saved output agreement is distinguished from independent numerical reproduction throughout. Current notebook copies may differ from the versions used to assemble the deck.

## Review coverage

The counts below describe demonstrated open defects in the scoped evidence record. They are not accuracy percentages. A full inventory of chart components was not established, so denominators are unknown. Zero means no demonstrated defect recorded in that category, not a verified pass. The source list nevertheless includes every slide from 1 through 46.

Presentation quality:

| Category | Observed defects | Assessment |
|---|---|---|
| Usefulness and completeness | 4 / unknown | Missing content or heading/body mismatch recorded on slides 12, 26, 27, 45. |
| Analytical clarity | 4 / unknown | Minimum-weight contrast, scaling section, effective operator, and modal identity need clarification. |
| Visual/interaction consistency | 0 / unknown | Embedded figures inspected; full-slide rendering not performed. |

Analytical correctness and robustness:

| Category | Observed defects | Assessment |
|---|---|---|
| Source authority/confidence | 0 / unknown | Four exact figure matches; historical provenance gaps remain unverified. |
| Value accuracy | 2 / unknown | Hamiltonian weight and written effective-operator result conflict with independent calculations. Additional wording/definition problems are detailed above. |
| Within-chart agreement | 2 / unknown | Slides 35 and 37 have modal interpretation/scale conflicts. |
| Complete source details | 0 / unknown | New list supplies paths and caveats; historical figure origins remain partly unresolved. |
| Cross-artifact consistency | 3 / unknown | Slide 8, slide 11, and the normalization section conflict with saved notebook outputs/settings. |
| Data-quality controls | 0 / unknown | Matrix/netlist checks passed; downstream populations were not exhaustively profiled. |
| Conclusion support | 2 / unknown | Modal growth/phase claims on slides 35/37 need revision; broader GSN qualifications are also described above. |
