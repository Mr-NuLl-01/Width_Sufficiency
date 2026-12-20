# Lean 4 verification: fixed finite product-refresh model

This package uses Lean 4.24.0 at commit `797c613eb9b6d4ec95db23e3e00af9ac6657f24b`, Mathlib v4.24.0 at `f897ebcf72cd16f89ab4577d0c826cd14afaafc7`, and Tianhao Chen's public formalization at `cb374ec23ceb2db6fd827fa88c400dd51a0a979c`. It was checked on Linux x86_64, with warnings treated as errors. The official Mathlib compilation cache was used; six author modules were recompiled locally, followed by the five new modules.

## What was checked

| File | Names and meaning |
|---|---|
| `VectorRefresh.lean` | `JepaDimension.fullStateComponentLoss_expand` ties the actual paired squared loss to conditional moments. `vectorMSE_bound` works even when the prediction head reads the whole vector. `minimum_attains_of_background` and `every_vector_minimum_background` prove attainment and exclusion of all task-dependent codes when full-covariance-white background features are feasible. The scored quantity is the **sum** of losses over coordinates; dividing by positive d gives the paper's averaging convention. |
| `WhiteWitness.lean` | `exists_fullWhite_background`, `fullWhite_background_dim` give precisely the row-only feasibility boundary d ≤ M−1. `fixed_world_vector_every_global_minimum` discharges the witness and comparison hypotheses on the original 10,000-by-100 state space for every d ≤ 9,999. It does not classify minimizers at d ≥ M. |
| `SlicedRefresh.lean` | `scalar_before_expect` evaluates the same expected finite-batch original-grid scalar score at a uniformly selected row replacement, with a 1/4000 lower gain coefficient. `single_table_expected_gain` swaps the finite direction average with the expectation over one common replacement, not one differently chosen replacement per direction. `every_sliced_minimum_background` and `every_tight_frame_minimum_background` give all-minimum background conclusions for the finite sliced score. `tight_frame_square` identifies the Euclidean normalization when the directions' second-moment matrix is τI. The sliced result is conditional on attainment. |
| `FiniteBayes.lean` | `readout_background_chance`, `full_input_99`, `white_minimum_1`, `tight_frame_minimum_1` connect a fixed 100-class future task to 99% full-input accuracy and 1% at any supported optimum. The downstream distributions may be stochastic; there is no hidden linear-readout restriction. |
| `SpectrumMass.lean` | `JepaSpectrum.first_block`, `second_block`, `third_block` prove the three saturation/equality cases algebraically once the spectral masses, capacities, and three ordered eigenvalues are supplied. The derivation of the spectral block decomposition, the readout partitions after d ≥ M, and the full set of possible downstream scores outside the blind interval are analytic results in the report, not proved by this module. |

The finite slicing score averages the **full scalar alignment and regularizer** across the direction family. For a tight frame of unit directions, τ=1/d and this alignment is the standard mean squared vector alignment. For a merely separating, non-tight frame it is a weighted quadratic form instead. The continuous spherical integration/attainment and rank results, an encoder with cross-sample/cross-view batch normalization, and optimization trajectories are not formalized in these files. The numeric side certificate is separate exact arithmetic supporting an analytic rank argument, not an output of Lean.

## Replaying the audit

1. Install the official Lean 4.24.0 toolchain; make its `lean` and `lake` available on PATH.
2. Clone the official repositories [Mathlib](https://github.com/leanprover-community/mathlib4) and [the original paper](https://github.com/jsmy-CTH/why-jepa-can-fail) and check out the commits above.
3. In the Mathlib checkout, install the lockfile dependencies and run `lake exe cache get`. The relevant import roots are the ones in these files and in the six author modules named in `replay.sh`.
4. Run `bash replay.sh /path/to/mathlib4 /path/to/author-repo /path/to/new-build-dir`. The script checks both pinned revisions and the compiler commit. It writes each module's genuine Lean output to the designated build directory and prints its exit code.
5. From this directory, `sha256sum -c MANIFEST.sha256` verifies the five sources, replay script, and scope note. The numeric side certificate has a separate manifest.

The author code and compiled Mathlib caches are not redistributed in this package. The replay reports that the named new results depend only on the standard Lean assumptions `propext`, `Classical.choice`, and `Quot.sound`. There are no unproved placeholders in the delivered proofs. This statement concerns the listed declarations and dependencies, not an assertion that every analytical result in either paper was formalized.

