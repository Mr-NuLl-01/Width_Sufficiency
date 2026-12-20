# Optional technical supplement: contiguous refresh windows and SGD

This is separate from the paper's IID-batch theorem. The model is still a two-sign normalized alignment problem, but a batch is a block of n consecutive adjacent pairs in one trajectory, and its last state initializes the next block. The weight is held fixed within the block, then receives one projected gradient and retraction step. Test data are independent of the training trajectory conditional on the fitted weight.

Write U=A'/A and V=B'/B for independent sign increments with means α and β, D=AB, W=(U+V)/2, J=UV, m=(α+β)/2, ρ=αβ, and ν=(1+ρ)/2. At the slow axis the tangent gradient is s_t=D_tW_t. Since WJ=W, its autocovariance at lag k≥1 is m²ρ^(k−1). Thus averaging n contiguous windows has variance
\[
 \frac{\nu}{n}+\frac{2m^2}{n^2}\sum_{\ell=1}^{n-1}(n-\ell)\rho^{\ell-1},
\]
whereas averaging n fresh pairs has variance ν/n. The long-run single-pair variance is ν_lr=ν+2m²/(1−ρ). With α=0.995, β=98/99 and n=128 the finite contiguous-block variance is 0.5757066, versus 0.00775371 for IID pairs.

The parameter-dependent Markov process also admits a small-step stationary limit. The conditional cosine term has mean mD, so applying the IID analysis directly is not valid. Use the corrected angle z=θ+ηκD cos(2θ)/n, with κ=m/(1−ρ). To first order its block increment is a deterministic half-Rayleigh drift plus the average of martingale differences
\[
 M_i=( (V_i-U_i)/2 +(\alpha-\beta)/2 )\sin(2\theta)
 +D_i[W_i+\kappa(J_i-1)]\cos(2\theta).
\]
The correction works because E[W+κ(J−1)]=0, and orthogonality of the martingale differences within the block eliminates cross terms. At the slow axis, the conditional variance of their average is ν_lr/n: W(J−1)=0 and E(J−1)²=2(1−ρ). At the other axis, both U=V=+1 and U=V=−1 have positive probability and give different cosine increments, yielding a uniform positive noise variance in a neighborhood.

For fixed n, α and β, the log-Lyapunov comparison and compact-generator proof extend with the O(η²) correction remainder, as detailed in SGD连续窗口的相关站态.md. Every invariant family concentrates at the slow axis as η→0, and θ/√η tends to N(0,ν_lr/[2n(α−β)]). In the binary readout with σ=c√η, the limiting mean accuracy is
\[
 \frac12+\frac{\beta}{\pi}
   \arctan\!\left(\frac{\sqrt{\nu_{\rm lr}/[2n(\alpha-\beta)]}}{c}\right).
\]
The joint chain on the projective angle and D is compact and Feller; an invariant law exists. Its no-atom result follows by applying the maximal-atom argument to both D-conditioned measures: the all-diagonal block, twice if necessary, returns to its D and has no finite orbit off the axes, while a same-D all-off-diagonal block moves both axes off them. Thus for 0 < η < 1/2 exact unnoised readout (conditional on the realized weights) can still be good; at fixed positive noise the stationary readout tends to chance as the step vanishes. Neither invariant uniqueness nor finite-run mixing is asserted.

In an independent finite-horizon run (α=.9, β=.6, n=8), the limiting Gaussian for contiguous blocks has variance .66993, and the limiting invariant noisy Bayes accuracy is 71.31%, versus the IID stationary prediction of 65.00% at the same noise scale. At four prespecified step sizes the actual endpoint noisy lower bounds were 72.39%, 70.57%, 71.53%, and 72.20%. All 1,536 endpoint records, seed, and chosen horizons are supplied under contiguous_sanity/. The finite-horizon second moments are descriptive. The limit proved here for correlated windows is in distribution; second-moment convergence in Appendix J is proved for IID batches.

