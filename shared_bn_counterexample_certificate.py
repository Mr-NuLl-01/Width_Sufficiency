#!/usr/bin/env python3
"""Rigorous fixed-point interval evaluation for a two-view shared-BN example."""
from fractions import Fraction as Q
from math import comb, isqrt, lcm, factorial

# All analytic inputs are exact rationals except the explicitly enclosed
# exp/sqrt/trigonometric operations. Integer endpoints represent values / P.
P = 10**48
ZERO = (0, 0)
ONE = (P, P)

def ceildiv(n, d):
    assert d > 0
    return -((-n)//d)

def enclose(q):
    q = Q(q)
    return q.numerator*P//q.denominator, ceildiv(q.numerator*P,q.denominator)

def add(A, B):
    return A[0]+B[0], A[1]+B[1]

def sub(A, B):
    return A[0]-B[1], A[1]-B[0]

def scale(A, q):
    q = Q(q)
    lo,hi = sorted((A[0]*q.numerator,A[1]*q.numerator))
    return lo//q.denominator, ceildiv(hi,q.denominator)

def mul(A, B):
    xs=[a*b for a in A for b in B]
    return min(xs)//P, ceildiv(max(xs),P)

def div(A, B):
    assert B[0]>0
    return min(a*P//b for a in A for b in B), max(ceildiv(a*P,b) for a in A for b in B)

def sq(A):
    low,high=A
    return (0 if low<=0<=high else min(low*low,high*high)//P,
            ceildiv(max(low*low,high*high),P))

def sqrt(A):
    assert A[0]>=0
    lo,hi=isqrt(A[0]*P),isqrt(A[1]*P)
    return lo,hi+(hi*hi<A[1]*P)

def exp_minus(x, n=96):
    assert 0<=x<n+2
    v=s=Q(1)
    for k in range(1,n+1):
        v *= x/k
        s += v
    hi = s + v*x/(n+1)/(1-x/(n+2))
    return enclose(1/hi)[0], enclose(1/s)[1]

def cmul(A, B):
    a,b=A
    c,d=B
    return sub(mul(a,c),mul(b,d)), add(mul(a,d),mul(b,c))

def cexp_i(X):
    # First compute exp(iX/256). Taylor remainders for cos and sin
    # are bounded by |x|^(n+1)/(n+1)! (all derivatives bounded by 1).
    x=scale(X,Q(1,256))
    xf=Q(max(abs(x[0]),abs(x[1])),P)
    xx=sq(x)
    cosine=vc=ONE
    sine=vs=x
    n=23
    for k in range(1,n+1):
        vc=scale(mul(vc,xx),Q(-1,(2*k-1)*(2*k)))
        cosine=add(cosine,vc)
        vs=scale(mul(vs,xx),Q(-1,(2*k)*(2*k+1)))
        sine=add(sine,vs)
    c_err=enclose(xf**(2*n+1)/factorial(2*n+1))[1]
    s_err=enclose(xf**(2*n+2)/factorial(2*n+2))[1]
    c=(cosine[0]-c_err,cosine[1]+c_err)
    s=(sine[0]-s_err,sine[1]+s_err)
    z=c,s
    for _ in range(8):
        z=cmul(z,z)
    return z

def compare(n, p, alpha,beta, raw_amplitude, eps, dt, maxj):
    # Positive j weights include the matching negative j. j=0 is zero.
    nodes=[]
    for j in range(1,maxj+1):
        pj=exp_minus((j*dt)**2/2)
        wj=scale(pj, 2*dt*(Q(1,2) if j==maxj else 1))
        nodes.append((pj,wj))
    rows=[]
    for k in range(2*n+1):
        frac=Q(k,2*n)
        center=raw_amplitude*(2*frac-1)
        variance=raw_amplitude**2*(1-(2*frac-1)**2)
        var_eps=variance+eps
        scale_den=sqrt(enclose(var_eps))
        xp=div(enclose(raw_amplitude-center),scale_den)
        xm=div(enclose(-raw_amplitude-center),scale_den)
        ep,em=cexp_i(scale(xp,dt)),cexp_i(scale(xm,dt))
        jp,jm=(ONE,ZERO),(ONE,ZERO)
        R0=Rextra=ZERO
        for pj,wj in nodes:
            jp,jm=cmul(jp,ep),cmul(jm,em)
            real=add(scale(jp[0],frac),scale(jm[0],1-frac))
            imag=add(scale(jp[1],frac),scale(jm[1],1-frac))
            R0=add(R0,scale(mul(wj,add(sq(sub(real,pj)),sq(imag))),n))
            cos_diff=add(mul(jp[0],jm[0]),mul(jp[1],jm[1]))
            Rextra=add(Rextra,scale(mul(wj,sub(ONE,cos_diff)),Q(1,2*n)))
        unit_align=enclose(raw_amplitude**2/(n*var_eps))
        rows.append((R0,Rextra,unit_align))

    def one_rate(rho):
        probs=(2*(1-rho)*p*(1-p),rho*p+(1-rho)*p*p,
               rho*(1-p)+(1-rho)*(1-p)**2)
        assert sum(probs)==1
        den=lcm(*(p.denominator for p in probs))
        numer=[int(q*den) for q in probs]
        assert sum(numer)==den
        pp=[[a**k for k in range(n+1)] for a in numer]
        align_num_lo=align_num_hi=reg_num_lo=reg_num_hi=mass=0
        for m in range(n+1):
            for b in range(n-m+1):
                weight=(comb(n,m)*comb(n-m,b)*pp[0][m]*
                        pp[1][b]*pp[2][n-m-b])
                reg0,reg_extra,al_u=rows[2*b+m]
                reg=add(reg0,scale(reg_extra,m))
                align=scale(al_u,m)
                reg_num_lo+=weight*reg[0]
                reg_num_hi+=weight*reg[1]
                align_num_lo+=weight*align[0]
                align_num_hi+=weight*align[1]
                mass+=weight
        dd=den**n
        assert mass==dd
        return ((reg_num_lo//dd,ceildiv(reg_num_hi,dd)),
                (align_num_lo//dd,ceildiv(align_num_hi,dd)))
    A=one_rate(alpha)
    B=one_rate(beta)
    R= sub(A[0],B[0])
    align= sub(A[1],B[1])
    F05=add(scale(R,Q(1,20)),scale(align,Q(19,20)))
    F50=add(scale(R,Q(1,2)),scale(align,Q(1,2)))
    return dict(R_slow=A[0], R_fast=B[0], slow_minus_fast_reg=R,
                slow_minus_fast_align=align, slow_minus_fast_F05=F05,
                slow_minus_fast_F50=F50)

def fshow(A, d=14):
    fac=10**d
    a=A[0]*fac//P
    b=ceildiv(A[1]*fac,P)
    return "[" + ", ".join(("-" if k<0 else "")+f"{abs(k)//fac}.{abs(k)%fac:0{d}d}" for k in (a,b)) + "]"

if __name__ == '__main__':
    common=(128,Q(1,100),Q(199,200),Q(98,99),Q(10),Q(1))
    paper=compare(*common,Q(5,8),8)
    minimal=compare(*common,Q(3,16),16)
    assert paper["slow_minus_fast_reg"][0] > enclose(Q(7366,10**6))[1]
    assert paper["slow_minus_fast_align"][1] < enclose(Q(-2113,10**6))[0]
    assert paper["slow_minus_fast_F50"][0] > enclose(Q(26,10**4))[1]
    assert paper["slow_minus_fast_F05"][1] < 0
    assert minimal["slow_minus_fast_reg"][0] > enclose(Q(22,10**5))[1]
    for label,cfg in [("paper 17 nodes [-5,5]",paper),
                      ("MINIMAL.md positive half 17 nodes [0,3], doubled",minimal)]:
        print(label)
        for x,v in cfg.items():
            print("  ",x, fshow(v))
    print("PASS: common raw marginal does not give a common expected shared-BN SIGReg.")

