#!/usr/bin/env python3
"""Exact rational rank-exclusion arithmetic for finite-table sphere SIGReg.

No neural training. Analytical reduction and covered parameter ranges are in
RANK_CERTIFICATE.md. The decimal displays are not inputs.  Python's Fraction
is used for every inequality involved in the certificate.
"""
from fractions import Fraction as Q
from math import comb
import argparse

N, M = 128, 10_000
WEIGHT = Q(1, 20)
ALPHA = Q(199, 200)
KAPPA = (1 - WEIGHT) * (1 - ALPHA) / 2
GRID_STEP = Q(1, 100)
BINS = 200
ROUND_DEN = 10**12

def exp_minus_interval(x):
    """Enclose exp(-x) by signed Taylor remainders at degrees 99 and 100."""
    term = Q(1)
    total = Q(1)
    for k in range(1, 100):
        term *= -x / k
        total += term
    low, high = total, total + term * (-x / 100)
    assert low <= high
    L = (low.numerator * ROUND_DEN) // low.denominator
    H = -((-high.numerator * ROUND_DEN) // high.denominator)
    assert 0 <= L <= H <= ROUND_DEN
    return Q(L, ROUND_DEN), Q(H, ROUND_DEN)

def nodes():
    for j in range(1, 9):
        t = Q(5*j, 8)
        p_lo, p_hi = exp_minus_interval(t*t/2)
        w_factor = Q(5,8) * (1 if j == 8 else 2)
        # Combines +/- t; at ±5 there are two half weights.
        yield (t, p_lo, p_hi, w_factor*p_lo, w_factor*p_hi)

def beta_cdf(a, b, x):
    """Exact I_x(a,b) for integer parameters, from its binomial tail."""
    if x <= 0: return Q(0)
    if 1 <= x: return Q(1)
    m, n = x.numerator, x.denominator
    length = a+b-1
    denom = n**length
    power = sum(comb(length, j)*m**j*(n-m)**(length-j) for j in range(a))
    return Q(denom-power, denom)

def beta_clipped_square(a,b,q,c):
    """E[(q-cS)_+^2], S~Beta(a,b), via the three truncated moments."""
    assert q > 0 and c >= 0
    if c == 0: return q*q
    u = min(Q(1),q/c)
    m0 = beta_cdf(a,b,u)
    m1 = Q(a,a+b)*beta_cdf(a+1,b,u)
    m2 = Q(a*(a+1),(a+b)*(a+b+1))*beta_cdf(a+2,b,u)
    ans = q*q*m0 - 2*q*c*m1 + c*c*m2
    assert 0 <= ans <= q*q
    return ans

def certify(dim,rank,design='independent'):
    assert dim>rank>0 and dim%2==rank%2==0
    a,b=rank//2,(dim-rank)//2
    g=list(nodes())
    # Exact upper bound for the expected Gaussian-row comparator, above the
    # common characteristic-statistic floor.
    if design == 'independent':
        budget = KAPPA*(1-Q(1,M)) + WEIGHT*sum(
            wh*(ph*ph/(N-1)+Q(N-1,M)*(1-pl*pl)) for _,pl,ph,_,wh in g)
    else:
        assert design=='paired' and M%2==0
        budget = KAPPA + WEIGHT*sum(
            wh*(ph*ph/(N-1)+Q(N-1,M)*(1-pl*pl)**2) for _,pl,ph,_,wh in g)
    vmax = GRID_STEP*BINS
    # Beyond vmax even the variance cost alone exceeds the comparator.
    assert KAPPA*vmax > budget
    min_margin = None
    min_bin = None
    for k in range(BINS):
        lo,hi=GRID_STEP*k,GRID_STEP*(k+1)
        J=KAPPA*lo+WEIGHT*(N-1)*sum(
            wl*beta_clipped_square(a,b,1-Q(N,N-1)*ph,(t*t/2)*hi*Q(dim,rank))
            for t,_,ph,wl,_ in g)
        margin=J-budget
        if min_margin is None or margin<min_margin:
            min_margin,min_bin=margin,k
    # Output intervals use rational directed rounding, not floating point.
    def decimal_interval(q, digits=12):
        v=10**digits
        return [str(Q((q.numerator*v)//q.denominator,v)),str(Q(-((-q.numerator*v)//q.denominator),v))]
    print(f"dimension={dim} padded_rank={rank} design={design} bins={BINS} worst_bin={min_bin}")
    print("budget_interval",decimal_interval(budget))
    print("minimum_margin_interval",decimal_interval(min_margin))
    print("verdict", "CERTIFIED EXCLUDED" if min_margin > 0 else "UNRESOLVED")
    return min_margin

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--dim",type=int,default=1000)
    parser.add_argument("--rank",type=int,default=32)
    parser.add_argument("--design",choices=("independent","paired"),default="independent")
    args=parser.parse_args()
    assert certify(args.dim,args.rank,args.design) > 0

