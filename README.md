# Width Is Not Predictive Sufficiency

**Finite Counterexamples for Whitened JEPA and Sliced LeJEPA** · Yifei Wang · [中文导读](#中文导读)

[Read the paper (PDF)](manuscript/main.pdf) · [LaTeX source](manuscript/main.tex) · [Reproduce the results](#reproduce-the-results) · [Evidence by claim](#evidence-by-claim) · [Citation](CITATION.cff) · [Licenses](LICENSES.md)

[GitHub Release v1.0](https://github.com/Mr-NuLl-01/Width_Sufficiency/releases/tag/v1.0) · [Archived reproducibility package and version DOI](https://doi.org/10.5281/zenodo.25434727)

The observation in this model records a background and a class. From the current observation, a decoder can predict the next class with **99%** accuracy. The background changes even more slowly than the class, however, and supplies thousands of orthogonal directions. At widths up to **9,999**, every globally optimal whitened self-predictor uses only those background directions. Even a decoder that knows the entire coding table scores just **1%**, the chance rate for 100 classes.

The two thresholds mark different events: when the best optimal code first recovers the task, and when the worst one does.

| Embedding width `d` | Optimal downstream Bayes accuracy in the fixed 100-class whitened model |
|---|---|
| 1–9,999 | Every global optimum gives 1%. |
| 10,000 | The lowest optimal accuracy is (197/99)% (about 1.9899%); the highest is 99%. Both attain the same minimum prediction loss. |
| 10,098–999,999 | Every global optimum gives 99%; 999,999 is the largest feasible centered white width. |

The paper gives the discrete set of attainable accuracies at every intermediate width. In a separate construction, 14 independent slow binary factors yield 16,383 orthogonal slow directions. Here the slow directions are products of the binary factors.

### Other objectives and readouts

- **Sliced regularization.** With 10,000 background states and batches of 128, the certified covariance ranks are **at least** 41, 61, 65 and 69 at widths 100, 512, 1,000 and 4,096, respectively. A separate result keeps the batch size at 128 and allows the number of background states to grow with the width: for each `d ≥ 64`, there are finite worlds where every optimum has full rank yet is independent of the class. Neither result imposes whitening.
- **An auxiliary prediction target.** In the whitened model, fix an auxiliary target that distinguishes all classes. With a linear auxiliary head, there is a sharp weight threshold above which every optimum predicts the next class as well as the full observation. An unrestricted measurable head behaves differently: at every width from 1 to 9,999 and every positive target weight, the combined loss has an infimum but no minimizer.
- **Noise at readout.** At widths 2–9,999, the population gradient flow on whitened tables has 99% exact accuracy at every finite time, almost surely from an initialization with a density. On the same trajectory, accuracy with any fixed positive Gaussian readout noise tends to 1%.

A separate shared-BatchNorm construction also has full-rank, class-blind optima in a sufficiently small positive-radius regime. There isotropy holds **in the small-radius limit**, not necessarily at each nonzero radius.

These statements concern specified population objectives and finite models. The separately reported ReLU/SGD runs concern training trajectories, rather than which representations are globally optimal. The starting point is [Chen's finite scalar construction](https://arxiv.org/abs/2612.26987v1). [Balestriero and LeCun](https://arxiv.org/abs/2610.39302v1) give prior spectral selection and nuisance-mode occupancy results for whitened alignment; here the refitted self-prediction head and all attainable Bayes scores at tied widths are analyzed explicitly.

## Evidence by claim

| Where to look | What one can check |
|---|---|
| [Manuscript and full arguments](manuscript/main.pdf) | Width thresholds and attainable scores; separate fixed-target and readout theorems. |
| [Lean scope, by declaration](lean/LEAN_SCOPE.md) | Five modules on the finite model, including the blind-width regime, finite-direction sliced comparisons and Bayes scores. Continuous-sphere rank and optimization dynamics are **not** claimed as Lean results. |
| [Rank certificate output](spectral_audit/sigreg_rank_certificate_final_stdout.json) · [checker](spectral_audit/sigreg_rank_certificate.mjs) | Explicit lower bounds by exact integer/rational interval tests. Preserved comparison runs live in [`control_runs/`](spectral_audit/control_runs/). |
| [Controlled experiments](experiments/README.md) | Run design, per-seed endpoints and trajectories, raw synthetic arrays, and the continuation experiment. |
| [Additional results](supplements/README.md) | Shared normalization, stochastic dynamics, noise and transition perturbations; notes and replay paths. |

## Reproduce the results

In a fresh checkout on Linux, create a Python 3.12 environment and install the [pinned Python dependencies](requirements.txt). The quick check also needs Node.js with native BigInt, `sha256sum`, `diff` and Bash.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
bash verify_evidence.sh
```

The quick check recomputes certificates and checks reported metrics against the stored arrays. It neither retrains the networks nor compiles the Lean proofs. For the manuscript build use `bash manuscript/build.sh` in a working tree; for seed-level reruns see [the experiment guide](experiments/README.md).

**Lean replay.** Use Lean **4.24.0**, Mathlib **v4.24.0**, and the exact two Git revisions in [the scope note](lean/LEAN_SCOPE.md). Install the Mathlib dependencies and fetch its compiled cache first. From the root of this repository, with the three variables set to the two checked-out repositories and a separate new output directory:

```sh
bash lean/replay.sh "$MATHLIB_DIR" "$CHEN_REPO" "$BUILD_DIR"
```

The [reference guide](docs/REFERENCE_AUDIT.md) identifies the editions cited in the paper and the results used from each.

**Use of AI.** Yifei Wang used GPT-6.2 Astra in this research to develop and check arguments, write and run computational experiments, and prepare the manuscript.

## 中文导读

从当前观测出发，预测下一个类别的准确率是 **99%**。观测里还有一项背景信息，它比类别变化得更慢，足以提供数千个正交方向。只要表示宽度不超过 9,999，全协方差白化自预测的所有全局最优解就都只保留背景：哪怕解码器完全知道编码表，也只能猜中 1%。

同一世界里，把宽度增到 **10,000**，最差和最好的最优解分别能达到 **(197/99)%（约 1.9899%）和 99%**；直到 **10,098**，所有最优解才都恢复到 99%，一直持续到可行的最大宽度 999,999。这个例子说明，在这里，**表示很宽且协方差满秩，也可能丢掉指定任务的全部信息**。另一个构造只用 14 个独立的慢二元因子，就能产生 16,383 个慢方向。

- **有限批量切片 LeJEPA：** 在固定的 10,000 背景态例子中，四个宽度上的秩分别**至少**为 41、61、65、69，并非这些维度全部满秩。允许按给定宽度另选足够大的有限背景后，另一定理才给出「所有最优解满秩且仍与类别独立」。
- **固定目标与读出：** 给白化目标加上预先指定、能分辨各类别的预测量，线性辅助头出现精确阈值；若允许任意可测辅助头，在此例的 1–9,999 维上，任意正权重的联合损失下确界都不可达。在宽度 2–9,999、初始矩阵具有密度时，文中指定的 Stiefel 梯度流几乎必然在每个有限时刻都能无噪读出 99%；沿同一轨迹，读出端加入任意固定正高斯噪声后，准确率却渐近回到 1%。
- **共享批归一化：** 另一构造在足够小的正半径下得到满秩、仍与类别独立的最优表示；各向同性是半径趋于零时的极限结论。
- **从哪看起：** [论文 PDF](manuscript/main.pdf) 给出推导；[Lean 覆盖范围](lean/LEAN_SCOPE.md) 说明哪些结论经过内核机检；[精确秩证书](spectral_audit/sigreg_rank_certificate_final_stdout.json) 可用整数运算复核；[实验索引](experiments/README.md) 列出原始合成数据和按种子留存的轨迹。实验趋势、解析结论与形式化证明分别标明。

[中文研究摘要](docs/中文摘要_研究结果.md) · [其他补充材料](supplements/README.md) · [引用信息](CITATION.cff) · [许可说明](LICENSES.md)
