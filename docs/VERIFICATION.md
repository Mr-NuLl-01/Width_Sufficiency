# Verification by claim

The paper establishes results for its stated finite objectives, not the prevalence of a behavior in trained models. The mathematical evidence has different scopes.

| Check | What was actually checked |
|---|---|
| Pinned Lean replay | Six upstream modules and five modules in this repository compiled on Linux x86-64 with pinned Lean **4.24.0** and Mathlib **v4.24.0**. Each module returned zero with warnings treated as errors. See [declaration-level scope and exact toolchain commits](../lean/LEAN_SCOPE.md). |
| Fixed rank and scalar coefficients | Replayed both JavaScript checkers and compared their active JSON outputs byte-for-byte; reran the Python interval/coefficient checks for the pointwise and shared-normalization constructions. The fixed-world certificate gives **lower** bounds only, not proof of full rank at those widths. |
| Seeded trajectories | Recomputed stored data metrics for the 64 primary, 16 axis-control, and 16 continuation records. The largest recomputed loss discrepancy was less than 1.7e-15; the largest whitening-matrix error was less than 1.8e-13. This checks the supplied arrays; it is not retraining, an infinite-time limit, or a comparison against deployed systems. |
| White gradient trajectory | Replayed the independent two-successor covariance identity with exact rational arithmetic and the specified width-1000 example's readout calculations. The ~1.021% noisy upper bound is a bound for that particular point, not for every code of the same loss. |
| Paper source | Rebuilt the article from the published LaTeX source with XeLaTeX; the bibliography, figures, theorem links and byline were checked in the compiled PDF. The 12 citations are [matched to primary sources](REFERENCE_AUDIT.md). |

Run `bash verify_evidence.sh` from the repository root. The full Lean replay is a separate three-argument command described in [the scope note](../lean/LEAN_SCOPE.md). Arithmetic certificates, Lean proofs, analytic arguments and seeded numeric records are not interchangeable.
