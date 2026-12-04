# Slide insertion guide

For the 47-slide version of 102426_Ascoli_RVA.pptx inspected on 23 October 2026. All original slide numbers refer to that version, before any insertions. The source PowerPoint has not been edited.

| New slide | Topic | Placement |
|---|---|---|
| 1 | Postsynaptic gain preserves the connection pattern | After original slide 4, “The Wij Comparison”. |
| 2 | Maximum-weight paths depend on the objective | After original slide 7, “EE Backbone – The Findings”. |
| 3 | Minimum-weight paths can cover all 32 E types | Replace original slide 9, “Mij EE Backbone – Minimum Weight”. |
| 4 | Full-network paths depend strongly on sign handling | Replace original slide 12, “What’s the path? Full 85 edition”. |
| 5 | Gain weighting strengthens full-network forwardness | Replace original slide 13, “Reordering the Matrix”. |
| 6 | The current scaling places both spectra at the boundary | After original slide 15; use in place of the placeholders on slides 16–17. |
| 7 | Gain weighting increases the E-to-I asymmetry | After original slide 19; use this comparison to update the claim on slide 18. |
| 8 | Cross-population feedback restrains the leading mode | Replace original slide 20, “Inhibitory Modulation (removed blocks)”. |
| 9 | Short inhibitory feedback paths dominate the expansion | Replace or follow original slide 22, “Inhibitory Modulation (Neumann Series)”. |
| 10 | DG motif composition survives the W-to-M comparison | Replace original slide 25, “Weighted Excitability Score”. |
| 11 | Motif ablations remove overlapping edge sets | Replace original slide 27, “Motif Ablation Stability Results”. |
| 12 | Gain weighting shifts chain weight toward inhibitory targets | Replace original slide 28, “Chains & Reciprocals”. |
| 13 | The dominant activity pattern changes with gain weighting | Replace original slide 35, “A Look at the Dominant Mode”; review slides 36–40 alongside it. |
| 14 | M has stronger non-normal geometry than W | After original slide 42, “Most of the operator is coupling between modes”. |
| 15 | Continuous-time responses retain a persistent component | Replace original slide 46, “Extension 5: ODEs & PDEs”. |

## Interpretation notes

- The newer block, Schur and Jacobian runs use spectral-radius target 1.0. Treat their near-zero continuous-time stability margins as numerical roundoff at the boundary, not proof of asymptotic stability. The Neumann calculation separately uses an additional gain of 0.85.
- New slide 3 replaces the old reversed-order interpretation with the current coverage-first minimum-path results.
- New slide 5 uses the available absolute-weight ordering comparison. It is not a matched Tarjan/RCM benchmark; such a benchmark is not present in these two analysis folders. The full-network results here are heuristic and should not inherit older significance claims.
- New slides 10 and 12 use current seed-11 null results. Those expected shares differ from the older values in the source deck.
- New slide 13 uses right eigenvectors of the verified post-by-pre operator. Review the older slides 34 and 36–40 for conflicting left/right labels and sign interpretations before keeping them.
- The blank section subtitles on slides 14, 24 and 29 do not need separate result slides.
- New slide 15 supplies an existing continuous-time result. It does not claim PDE analysis or nonlinear simulation.
- Sources, calculation definitions and qualifications are embedded in each slide’s speaker notes. The single-cell-type diagonal represents within-type coupling, not necessarily autapses.
