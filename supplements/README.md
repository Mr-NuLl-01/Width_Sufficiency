# Supplements | 补充材料

The [paper](../manuscript/main.pdf) contains the proofs. These entry points identify the accompanying material by topic.

| Topic | Companion material |
|---|---|
| Product-refresh model, width and readout | [中文研究摘要](../docs/中文摘要_研究结果.md) · [证明与边界](../docs/JEPA高维反例_证明与边界.md) · [14-factor and multi-horizon extension](../docs/背景多因子与多时域.md) |
| Finite-batch sliced rank | [Exact bound table and intervals](../spectral_audit/sigreg_rank_certificate_final_stdout.json) · [Independent Python certificate scope](../lean/numeric_side_certificate/RANK_CERTIFICATE.md) · [固定批量满秩](../docs/SIGReg_固定批量满秩.md) |
| Fixed-target recovery, noise and perturbations | [标签锚定与扰动稳定性](../docs/标签锚定与扰动稳定性.md) · [锐噪声刻度](../docs/锐噪声刻度_附录.md) |
| Shared batch normalization | [共享批量的显式反例](../docs/BN_共享批量的显式反例.md) · [Rank proof and explicit radius, §§5.2–6](../docs/SIGReg_BN_独立校准与共享反例.md) · [full-rank coefficient checker](../shared_bn_full_rank_certificate.py) · [independent fourth-moment check](../recheck_shared_bn_fourth.py) |
| Stochastic dynamics | [Dependent batches](../root_dynamics/DEPENDENT_BATCHES.md) · [小步长稳态极限](../root_dynamics/SGD小步长站态极限.md) · [continuous-window checks](../root_dynamics/contiguous_sanity/) |
| Stiefel gradient flow | [白化全梯度轨迹](../root_dynamics/白化全梯度轨迹_精确与有噪读出.md) · [replay](../root_dynamics/white_trace_flow_replay.py) · [stored output](../root_dynamics/white_trace_flow_results.json) |

The English paper and the [Lean verification scope](../lean/LEAN_SCOPE.md) specify the scope of the formal claims. Accompanying notes record additional derivations and numerical checks; they do not change a hypothesis of the paper.
