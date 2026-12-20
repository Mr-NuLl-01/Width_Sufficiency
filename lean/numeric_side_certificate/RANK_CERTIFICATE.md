# A finite rational rank certificate for the spherical soft-SIGReg score

This is an analytic reduction with a finite exact-rational arithmetic step, not a Lean theorem. It concerns the pointwise two-view population objective defined in the research report. It does not apply to batch-coupled encoders or training trajectories. A bound on affine rank is a bound on the rank of the *centered* covariance, not the nominal output dimension or the rank of an uncentered table.

## Score and common floor

Write \(v=\operatorname{tr}(\operatorname{Cov}Z)/d\) and \(\kappa=(1-\lambda)(1-\alpha)/2\).
For the product refresh process, each centered coordinate's lag-one covariance is at most its variance times \(\alpha\), because the eigenvalues on the three centered blocks are \(\alpha,\beta,\alpha\beta\) with \(0<\beta<\alpha<1\). Thus the two-view alignment contribution is at least \(\kappa v\), with equality for any background-only code. This uses the Euclidean score averaged over the \(d\) output coordinates.

For each nonzero quadrature node \(t\), put \(p=\exp(-t^2/2)\), \(q=Np/(N-1)\), and let \(\phi(tu)\) be the characteristic function of the projected code along unit direction \(u\). Then the exact finite-batch score is
\[
N|\phi-p|^2+1-|\phi|^2 = 1-\frac{N}{N-1}p^2+(N-1)|\phi-q|^2.
\]
The \(t=0\) node contributes zero and is excluded here. Subtract the common floor \(L_0=\lambda\sum_{t\ne0}w_t(1-Np_t^2/(N-1))\) from every score.

## Lower bound when the centered code fits in an \(r\)-plane

Choose an \(r\)-dimensional subspace containing the centered support (pad the true affine dimension if necessary). Let \(S\) be the squared length of the projection of a uniformly spherical direction onto this subspace. Splitting a standard Gaussian into components in and out of the subspace proves \(S\sim\mathrm{Beta}(r/2,(d-r)/2)\). Given \(S=s\), the direction within the subspace is uniform and its projection scale is \(\sqrt{s}\). Let \(\mu\) be the mean code. Translation by \(\mu\) changes the phase, not the modulus, of \(\phi\). By \(\cos(y)\ge1-y^2/2\) and averaging the in-subspace directional squared projection, the direction-conditional average of \(|\phi|\) is at least \(1-(t^2/2)s\,d v/r\). Because \(q\ge0\), \(|\phi-q|^2\ge (|\phi|-q)^2\); Jensen and nonnegativity yield
\[
F-L_0\ge\kappa v+\lambda(N-1)\sum_{t\ne0}w_t\,
\mathbb E\left[\left(1-q_t-\tfrac{t^2}{2}\tfrac{d}{r} vS\right)_+^2\right].
\tag{R}
\]
This lower bound applies even before the analytic theorem has proved every minimizer is background-only.

## Upper witness on the same finite world

Place \(M\) independent standard-normal vectors in \(\mathbb R^d\) onto the \(M\) background rows, ignoring the task factor. For any direction the row-averaged characteristic function has mean \(p\) and variance \((1-p^2)/M\). The mean centered variance per coordinate is \(1-1/M\), so the expected score minus \(L_0\) is
\[
U_{\rm ind}=\kappa(1-1/M)+\lambda\sum_{t\ne0}w_t\left[\frac{p_t^2}{N-1}+\frac{N-1}{M}(1-p_t^2)\right].
\]
At least one deterministic row table attains a score at most this expectation.

A slightly stronger witness at even \(M\) pairs independent draws as \(G,-G\). Then the mean centered variance is exactly one in expectation, and the empirical characteristic function is an average of \(M/2\) cosines. Since \(\mathbb E\cos^2(tG)=(1+p^4)/2\), its variance is \((1-p^2)^2/M\). Thus the paired upper budget is
\[
U_{\rm pair}=\kappa+\lambda\sum_{t\ne0}w_t\left[\frac{p_t^2}{N-1}+\frac{N-1}{M}(1-p_t^2)^2\right].
\]

## How the arithmetic is certified

The script uses \(\alpha=199/200\), \(M=10000\), \(N=128\), \(\lambda=1/20\) and the symmetric 17-node trapezoid formula. It forms lower and upper rational bounds for \(p_t\) using the signed Lagrange remainders of the degree-99 and degree-100 Taylor polynomials of \(\exp(-x)\) at zero and rounds these bounds outward. The upper budget uses upper weights, upper \(p\) for positive \(p^2/(N-1)\), and lower \(p\) for \(1-p^2\). The lower bound (R) uses lower weights and upper \(p\) in the subtraction \(1-q\). Above \(v=2\) the variance cost alone exceeds this upper witness. For \([a,b]\subset[0,2]\), the linear term is bounded by \(\kappa a\) and the decreasing expectation terms by their values at \(b\). There are 200 rational intervals, covering the entire closed range.

For \(S\sim\mathrm{Beta}(a_0,b_0)\), the moments of orders \(0,1,2\) truncated at \(h=\min(1,q/c)\) are the regularized Beta CDF at \(h\) with parameters \((a_0+i,b_0)\), multiplied by \((a_0)_i/(a_0+b_0)_i\). Expanding \((q-cS)_+^2\) gives the three-term expression in the script. Here \(a_0,b_0\) are positive integers and the CDF is a finite binomial tail, so no floating-point integration is used. All comparisons use exact rational arithmetic. The final printed bracket is rounded outward only for display.

For each run reporting a strictly positive margin at padded rank \(r\), every score with affine rank at most \(r\) is worse than the deterministic upper witness. Consequently every global minimizer (whose existence is separate) has affine rank at least \(r+1\). A nonpositive margin leaves that rank comparison unresolved; it is not evidence of an attained low-rank optimum.

## Reproduction and relation to the report

Run `python3 rank_certificate.py --dim 512 --rank 32 --design paired` or `python3 rank_certificate.py --dim 1000 --rank 44 --design paired`. The third logged run uses the independent comparator at nominal dimension 1000 and padded rank 32. These are independent auxiliary checks with a simple cosine inequality; the main research report may provide stronger bounds through a sharper, separately audited certificate. The numerical package is not part of the Lean kernel audit.

