#!/usr/bin/env python3
"""Exact rational bounds for the shared BN small-amplitude theorem."""
from fractions import Fraction as F
from math import factorial

N, M = 128, 10_000
lam, c, alpha, beta = F(1,20), F(19,40), F(199,200), F(98,99)

def exp_minus(x, m=96):
    # e^x partial sum and a geometric majorant for the tail; then invert.
    term = F(1); total = term
    for r in range(1, m + 1):
        term *= x / r
        total += term
    r = x / (m+2)
    assert r < 1
    tail = (term * x / (m+1)) / (1-r)
    return 1 / (total+tail), 1 / total

W = [F(0), F(0)]
W4 = W.copy()
P = W.copy()
for j in range(-8, 9):
    t = F(5*j,8)
    v = t*t
    w = F(5,8) / (2 if abs(j)==8 else 1)
    p = exp_minus(v/2)
    wp = exp_minus(v)
    for b in (0,1):
        W[b] += w*p[b]*v
        W4[b] += w*p[b]*v*v
        P[b] += w*wp[b]*v
# Q = (1-N)W + (N-1/2)P.
Q = [-(N-1)*W[1]+(N-F(1,2))*P[0],
     -(N-1)*W[0]+(N-F(1,2))*P[1]]
A = [c+lam*q for q in Q]
B = [c+lam*p/2 for p in P]
a_alpha_b=[A[0]-alpha*B[1], A[1]-alpha*B[0]]
gamma=[B[0]*(alpha-beta)+a_alpha_b[0]/M,
       B[1]*(alpha-beta)+a_alpha_b[1]/M]
D0_exact_upper=21*(1+2*lam*N*W[1])+864*lam*N*W4[1]
D0_generous=21*(1+2*lam*N*3)+864*lam*N*8
assert W[1]<3 and W4[1]<8
assert B[0]>0 and a_alpha_b[1]<-10
assert gamma[0]>F(15,10_000)
assert D0_exact_upper<D0_generous<45_065
h=F(1,10_000)
assert gamma[0]-D0_generous*h*h>F(1,1_000)
for key,val in {"W": W, "W4": W4, "P": P, "A0": A, "B0": B,
                "A0-alpha*B0": a_alpha_b, "gamma_BN": gamma}.items():
    print(f"{key:18s} enclosed: [{float(val[0]):.14g}, {float(val[1]):.14g}]")
print(f"D0 upper from interval: {float(D0_exact_upper):.12f}")
print(f"D0 generous upper: {float(D0_generous):.6f}")
print("PASS: strict margin in the displayed sufficient range.")

