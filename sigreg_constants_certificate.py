#!/usr/bin/env python3
"""Exact rational enclosure of the fixed-grid SIGReg constants (stdlib only)."""
from fractions import Fraction as Q

def exp_negative_interval(x, n=96):
    assert 0 <= x < n + 2
    term = partial = Q(1)
    for k in range(1, n + 1):
        term *= x / k
        partial += term
    # All Taylor terms for exp(x) are nonnegative; ratios in the omitted
    # tail are bounded by x/(n+2), so this is an enclosing geometric tail.
    tail = term * (x / (n + 1)) / (1 - x / (n + 2))
    return 1 / (partial + tail), 1 / partial

def add(a, b):
    return a[0] + b[0], a[1] + b[1]

def sub(a, b):
    return a[0] - b[1], a[1] - b[0]

def times(a, t):
    return (a[0] * t, a[1] * t) if t >= 0 else (a[1] * t, a[0] * t)

def point(t):
    return t, t

def show(a):
    # Display endpoints rounded outward to 12 decimal places.
    p = 10**12
    lo = a[0].numerator * p // a[0].denominator
    hi = -((-a[1].numerator * p) // a[1].denominator)
    def fmt(n):
        return ("-" if n < 0 else "") + f"{abs(n)//p}.{abs(n)%p:012d}"
    return f"[{fmt(lo)}, {fmt(hi)}]"

N = 128
M = 10_000
K = 100
lam = Q(1, 20)
alpha, beta = Q(199, 200), Q(98, 99)
c = (1 - lam) / 2
a = c * (1 - alpha)
W = sum_w = sum_wp = P = T = point(Q(0))
wp_first = None
sign_quad = None
for j in range(1, 9):
    t = Q(5*j, 8)
    w_over_p = Q(5, 16 if j == 8 else 8)
    p0 = exp_negative_interval(t*t/2)
    p1 = exp_negative_interval(t*t)
    p2 = exp_negative_interval(3*t*t/2)
    W = add(W, times(p0, 2*w_over_p*t*t))
    sum_w = add(sum_w, times(p0, 2*w_over_p))
    sum_wp = add(sum_wp, times(p1, 2*w_over_p))
    P = add(P, times(p2, 2*w_over_p))
    if j == 1:
        assert p0[0] > Q(4,5) and p0[1] < Q(N - 1,N)
        wp_first = times(p1, w_over_p)
        sign_quad = times(sub(times(p0, N - 1), times(p1, N)),
                          2 * lam * w_over_p * t*t)
    else:
        T = add(T, times(p1, w_over_p*j*j*t*t))
    if j == 2:
        assert p0[0] > Q(2,5) and p0[1] < Q(1,2)
assert wp_first and sign_quad
gamma = sub(point(c * (alpha - beta + (1 - alpha)/M)),
            times(W, lam*(N-1)/M))
escape_gap = times(sub(times(sum_wp, 2*N), times(sum_w, N - 1)), lam)
C = add(point(Q(1)), times(P, lam/((N-1)*a)))
def center_bracket_lower(d):
    assert d > 4
    return (wp_first[0] * (1 - C[1]*d*Q(25,128)/(d-1))
            - C[1] * 4*d*T[1] / ((d-2)*(d-4)))
expected_empirical_gaussian_excess = add(
    add(point(a*(1-Q(1,M))), times(P, lam/(N-1))),
    times(sub(sum_w,P), lam*(N-1)/M)
)
rank_one_coarse_gap = lam*(N-1)*Q(1,4)*Q(3,16)*Q(9,100)
assert W[1] < Q(171,50)
assert gamma[0] > Q(1,4000)
assert escape_gap[0] > Q(27,10)
assert sign_quad[0] > Q(43,100) > a
assert wp_first[0] > Q(2,5) and T[1] < 2
assert P[1] < 1 and C[1] < Q(6,5)
assert expected_empirical_gaussian_excess[1] < Q(34,10000)
assert rank_one_coarse_gap > Q(2678,100000)
assert rank_one_coarse_gap > expected_empirical_gaussian_excess[1]
coarse_d = 64
coarse_center_bracket = (
    Q(2,5) * (1 - Q(6,5)*coarse_d*Q(25,128)/(coarse_d-1))
    - Q(6,5)*4*coarse_d*2/((coarse_d-2)*(coarse_d-4))
)
assert coarse_center_bracket > Q(13,100)
assert center_bracket_lower(28) > Q(12,1000)
assert beta + (1-beta)/K == Q(99,100)
for k,v in [
    ("W",W), ("gamma at M=10000",gamma), ("escaping-mean gap",escape_gap),
    ("j=+/-1 regularizer sign improvement",sign_quad),
    ("sum w_j p_j^2 (j nonzero)",P), ("C = per-coordinate variance bound",C),
    ("w_1 p_1",wp_first), ("weighted higher-frequency sum",T),
    ("Gaussian expected finite-table cost minus baseline",expected_empirical_gaussian_excess),
    ("rank-one coarse cost minus baseline", point(rank_one_coarse_gap)),
    ("d=64 centering bracket using only coarse rational constants",point(coarse_center_bracket)),
]:
    print(f"{k}: {show(v)}")
for d in (28,32,64,512,1000):
    print(f"d={d} centering bracket lower bound: {show(point(center_bracket_lower(d)))}")
print("PASS: all inequalities checked by exact rational arithmetic.")


# One more analytic regime: true shared BN with small raw-radius cap.
W2_times_p = W3 = W4 = point(Q(0))
for j in range(1,9):
    t=Q(5*j,8)
    p=exp_negative_interval(t*t/2)
    p_squared=exp_negative_interval(t*t)
    w_over_p=Q(5,16 if j==8 else 8)
    W2_times_p=add(W2_times_p,times(p_squared,2*w_over_p*t*t))
    W3=add(W3,times(p,2*w_over_p*t**3))
    W4=add(W4,times(p,2*w_over_p*t**4))
eta=add(point(c),times(W2_times_p,lam/2))
bstar=times(sub(W,W2_times_p),lam*(N-1))
gamma_quad=sub(times(eta,alpha-beta+(1-alpha)/M),times(bstar,Q(1,M)))
assert gamma_quad[0]>Q(15,10000)
assert add(times(eta,1-alpha),times(bstar,-1))[1]<0
L=2*N
assert 11**2<N and 16**2==L
J2up=(1-lam)/N+6*lam*W[1]
J3up=lam*(4+Q(6,11))*W3[1]
J4up=lam*(4+Q(8,11)+Q(6,N))*W4[1]
Lambda_up=J4up+Q(36,16)*J3up+Q(552,L)*J2up
raw_radius=Q(1,12000)
hessian_margin=Lambda_up*L**2*raw_radius**2/2
assert Lambda_up<Q(11,2)
assert hessian_margin<Q(1252,10**6)<gamma_quad[0]
print("Shared BN: eta", show(eta), " b", show(bstar))
print("Shared BN quadratic row gap at original M", show(gamma_quad))
print("Shared BN derivative bound Lambda <=", show(point(Lambda_up)))
print("Shared BN raw radius 1/12000: remainder multiplier <=", show(point(hessian_margin)))
print("PASS: shared BN small-radius all-optimum margin is strictly positive.")

