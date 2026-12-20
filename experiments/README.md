# Experiments | 实验与原始数据

The figures and numerical tables in this repository come from finite **synthetic** worlds defined in the paper. The original per-seed outputs remain in their recorded directories; this page is an index, not a second copy.

| Study | Design, data and interpretation |
|---|---|
| ReLU versus linear parameterizations; GD versus mini-batch SGD | [Protocol and results (中文)](../dynamics_deep/DYNAMICS_REPORT_ZH.md) · [source](../dynamics_deep/experiment.py) · [primary design](../dynamics_deep/primary/design.json) · [all 64 endpoints](../dynamics_deep/primary/endpoints.csv) · [trajectories](../dynamics_deep/primary/traces.csv) · [tables and final parameters](../dynamics_deep/primary/tables_and_params.npz) |
| Same-network initialization and gradient direction | [16 axis controls](../dynamics_deep/axis_control/axis_endpoints.csv) · [curvature](../dynamics_deep/axis_curvature/axis_curvature.csv) · [gradient variance](../dynamics_deep/axis_variance/axis_gradient_variance.csv) |
| Longer training | [Continuation design](../dynamics_deep/continuation/continuation_design.json) · [all 16 continuation endpoints](../dynamics_deep/continuation/continuation_endpoints.csv) · [per-seed traces](../dynamics_deep/continuation/continuation_traces.csv) |
| Dynamics sanity checks | [One-step data](../root_dynamics/one_step_results.csv) · [small-step study](../root_dynamics/smallstep_sanity/) · [contiguous sampling](../root_dynamics/contiguous_sanity/) |

### Verify or retrain

From the repository root, `bash verify_evidence.sh` checks the stored outputs. To regenerate the primary paired runs without replacing them, activate the environment described in the [README](../README.md), then run:

```sh
cd dynamics_deep
python -B -u experiment.py --out rerun_primary
```

For the controls and continuation, see the exact design files and the [dynamics report](../dynamics_deep/DYNAMICS_REPORT_ZH.md). A finite-step, seed-specific observation is not an optimizer limit theorem. The primary runs, axis controls and continuations are reported separately. Each continuation keeps the original parameters and random stream; it is not an independent seed.

此页按研究问题组织实验。查一条轨迹时，先看设计文件与种子，再看该组 `endpoints` 和 `traces`。延长训练沿用原起点，因此不能把它当作一组新种子。原始模拟表保留在原目录。
