#!/usr/bin/env python3
"""Independent exact contractions for shared training BN's six fourth moments.

Uses literal centered record-by-source matrices rather than the comparison
certificate's hand-expanded trace/diagonal/Frobenius formulas. No output files.
Needs Python 3 and NumPy; run next to shared_bn_full_rank_certificate.py.
"""
from fractions import Fraction as F
from math import comb
from itertools import product
import numpy as np
from shared_bn_full_rank_certificate import moments

def independent_matrix_moments(n, alpha):
    L=2*n
    store={k:[0,0] for k in ('S4','ST2','SD2','V4','Y4','TY3')}

    def reduce_mats(a,b):
        diag=int(np.dot(np.diag(a),np.diag(b)))
        gr=int(np.trace(a))*int(np.trace(b))+2*int((a*b).sum())
        return diag,gr-3*diag

    def accumulate(name,pair,mult):
        for j,p in enumerate(pair):
            store[name][j]+=p*mult

    def mean_integers(arr,den):
        assert not (arr%den).any()
        return arr//den

    for k in range(n+1):
        copies=np.arange(k,dtype=np.int64)
        first=np.concatenate((copies,np.arange(k,2*n-k,2,dtype=np.int64)))
        second=np.concatenate((copies,np.arange(k+1,2*n-k,2,dtype=np.int64)))
        raw=np.eye(2*n-k,dtype=np.int64)[np.concatenate((first,second))]
        centered=L*raw-raw.sum(axis=0)
        x=centered[:n]
        a=mean_integers(centered.T@centered,L)
        b=mean_integers(x.T@x,n)
        t=mean_integers(x.sum(axis=0),n)
        delta=L*(raw[:n]-raw[n:])
        mass=comb(n,k)*alpha.numerator**k*(alpha.denominator-alpha.numerator)**(n-k)
        accumulate('S4',reduce_mats(a,a),n*mass)
        accumulate('ST2',reduce_mats(a,np.outer(t,t)),n*mass)
        accumulate('SD2',reduce_mats(a,delta.T@delta),mass)
        accumulate('V4',reduce_mats(b,b),n*mass)
        for y in x:
            z=int((y**4).sum())
            accumulate('Y4',(z,3*(int(np.dot(y,y))**2-z)),mass)
            q=int(np.dot(t,y**3))
            accumulate('TY3',(q,3*(int(np.dot(y,y))*int(np.dot(t,y))-q)),mass)
    den=n*L**4*alpha.denominator**n
    return {k:tuple(F(a,den) for a in v) for k,v in store.items()}

def skew_law():
    n=3; alpha=F(2,5); vals=(-1,2); prob={-1:F(2,3),2:F(1,3)}
    assert sum(v*prob[v] for v in vals)==0 and sum(v**3*prob[v] for v in vals)==2
    v=sum(a*a*prob[a] for a in vals); m4=sum(a**4*prob[a] for a in vals)
    audit={k:F(0) for k in moments(n,alpha)}
    for mask in product((0,1),repeat=n):
        for source in product(vals,repeat=2*n-sum(mask)):
            weight=alpha**sum(mask)*(1-alpha)**(n-sum(mask)); i=0
            x=[]; y=[]
            for keep in mask:
                z=source[i]; i+=1; weight*=prob[z]; x.append(z)
                if not keep:
                    z=source[i]; i+=1; weight*=prob[z]
                y.append(z)
            avg=F(sum(x)+sum(y),2*n)
            z=[u-avg for u in x]; zother=[u-avg for u in y]
            S2=sum(q*q for q in z+zother)/(2*n)
            T=sum(z)/n; V2=sum(q*q for q in z)/n; D=x[0]-y[0]
            terms=dict(S4=S2*S2,ST2=S2*T*T,SD2=S2*D*D,V4=V2*V2,Y4=z[0]**4,TY3=T*z[0]**3)
            for name,q in terms.items():
                audit[name]+=weight*q
    assert audit=={k:coef4*m4+coef22*v*v for k,(coef4,coef22) in moments(n,alpha).items()}
    print('PASS: skew-law complete enumeration agrees, variance',v,'and fourth moment',m4)

if __name__=='__main__':
    # Matrix contractions here are small exact integer operations (int64);
    # the binomial probabilities and sums use Python unbounded integers.
    for n,a in ((2,F(3,4)),(5,F(2,5)),(128,F(199,200))):
        assert independent_matrix_moments(n,a)==moments(n,a)
        print('PASS: exact literal-matrix contraction agrees for all 12 coefficients',n,a)
    skew_law()

