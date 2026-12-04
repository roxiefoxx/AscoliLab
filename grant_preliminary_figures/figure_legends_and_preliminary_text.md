# Figure legends and preliminary-results text (draft, verified claims only)

## Figure 1. Connectivity compressibility and non-normal transient amplification

(A) Cumulative fraction of squared singular values of the 85 × 85 type-level connectivity matrix W (post × pre; spectral radius normalized to 1; within-type connections retained). Two, three and five components capture 93.25%, 97.19% and 99.85% of the squared singular values. This describes matrix structure, not measured neural activity. (B) Transient gain G(t) = ‖exp(Jt)‖₂ for J = 0.95W − I, with time in units of τ. The spectral abscissa is α(J) = −0.05 per τ, so the linear system is asymptotically stable, yet G(t) peaks at 27.13 near t ≈ 1.25τ. A normal surrogate with the same spectrum (dashed) never exceeds 1.

## Figure 2. Gain-dependent inhibitory stabilization

Spectral abscissa of the full network, α(J) (blue), and of the excitatory-only subsystem, α(J_EE) (orange, dashed), as a function of gain g, with J(g) = gW − I. Shaded: the gain interval where the full network is stable and the excitatory-only subsystem is unstable. (A) Within-type connections retained: 0.9598 < g < 1. (B) Within-type connections removed (diagonal set to zero, each variant normalized independently): 0.8535 < g < 1. Dotted line: g = 0.95. Removing within-type connections is a population-level manipulation; the matrix contains no single-neuron autapses.

## Preliminary-results paragraph

The 85-type connectivity matrix (32 excitatory, 53 inhibitory) is strongly non-normal. Its singular-value spectrum is concentrated: two components capture 93.25% of the squared singular values, and five capture 99.85%. Treating the normalized matrix as a rate-model Jacobian, J = 0.95W − I, gives a spectral abscissa of −0.05 per τ, so the network is asymptotically stable. Its transient gain nevertheless reaches 27.13 near t ≈ 1.25τ, whereas a normal surrogate with the same spectrum never exceeds 1. Eigenvalue stability alone therefore does not describe transient behavior. For inhibitory control, the excitatory-only subsystem is unstable for g > 0.9598 when within-type connections are retained and for g > 0.8535 when they are removed, while the full network is stable for all g < 1 in both cases. At the canonical gain g = 0.95, the within-type-removed network lies in the inhibition-stabilized regime, but the retained-connections network does not. The inhibition-stabilized result therefore depends on within-type coupling.
