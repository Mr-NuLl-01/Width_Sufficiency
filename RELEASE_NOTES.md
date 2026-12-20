# v1.0 · Research reproducibility package

**Width Is Not Predictive Sufficiency: Finite Counterexamples for Whitened JEPA and Sliced LeJEPA**

- The [paper](manuscript/main.pdf) and its LaTeX source. In the fixed whitened model, the best optimal code first recovers the full 99% score at width **10,000**; all optimal codes recover it from width **10,098** onward.
- Five Lean modules with pinned dependencies and a replay script. The [declaration index](lean/LEAN_SCOPE.md) identifies the statements checked by the kernel.
- Integer/rational interval rank certificates, expected outputs and comparator controls. The fixed-world certified ranks are lower bounds, distinct from the separate full-rank existence theorem.
- Synthetic training designs, per-seed raw results, paired numerical controls and scripts for fresh runs. See the [experiment index](experiments/README.md) and [supplement index](supplements/README.md).
- MIT for the original software; CC BY 4.0 for the original manuscript as distributed in the PDF. See [the scope of the licenses](LICENSES.md).

To check the archive, run `bash verify_evidence.sh` with the software in the [README](README.md). The public archive covers the finite models and controlled training experiments described in the paper.
