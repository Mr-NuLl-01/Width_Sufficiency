#!/usr/bin/env python3
"""Exact moment coefficients for the shared-BN fourth-order rank theorem."""
from fractions import Fraction as Q
from itertools import product
from math import comb, isqrt

def exp_negative(x, n=96):
    assert 0 <= x < n+2
    s=t=Q(1)
    for k in range(1,n+1):
        t*=x/k
        s+=t
    return 1/(s+t*x/(n+1)/(1-x/(n+2))), 1/s

def point(x):
    return x,x

def add(a,b):
    return a[0]+b[0],a[1]+b[1]

def sub(a,b):
    return a[0]-b[1],a[1]-b[0]

def times(a,q):
    return (a[0]*q,a[1]*q) if q>=0 else (a[1]*q,a[0]*q)

def show(a,d=12):
    p=10**d
    lo=a[0].numerator*p//a[0].denominator
    hi=-((-a[1].numerator*p)//a[1].denominator)
    def f(q):
        return ("-" if q<0 else "")+f"{abs(q)//p}.{abs(q)%p:0{d}d}"
    return f"[{f(lo)}, {f(hi)}]"

def moments(N,alpha):
    # Each pair either shares one independent source scalar (probability alpha)
    # or uses two iid source scalars. U_l has mean zero, variance v, fourth
    # moment m4. Return coefficients in the order m4, v^2.
    L=2*N
    names=("S4","ST2","SD2","V4","Y4","TY3")
    out={k:[0,0] for k in names}
    cn=alpha.numerator
    dn=alpha.denominator
    def inc(name,cumul,pairing,num):
        out[name][0]+=cumul*num
        out[name][1]+=(pairing-3*cumul)*num
    for k in range(N+1):
        prob_num=comb(N,k)*cn**k*(dn-cn)**(N-k)
        if prob_num==0:
            continue
        # m and q are integer numerators of the total-batch and view-1
        # per-source weights, both using denominator L.
        m=[2]*k+[1]*(2*(N-k))
        q=[2]*N+[0]*(N-k)
        t=[a-b for a,b in zip(q,m)]
        t2=sum(x*x for x in t)
        m2=sum(x*x for x in m)
        m3=sum(x**3 for x in m)
        q2=sum(x*x for x in q)
        mq=sum(x*y for x,y in zip(m,q))
        mt=sum(x*y for x,y in zip(m,t))
        # S_2=U^TAU, V_2=U^TBU, with A and B represented below
        # at integer scale L^2.
        da=[L*x-x*x for x in m]
        db=[L*y-2*x*y+x*x for x,y in zip(m,q)]
        tra=L*L-m2
        trb=L*L-2*mq+m2
        tra2=L*L*m2-2*L*m3+m2*m2
        trb2=(L*L*q2+2*L*sum(y*(x*x-2*y*x) for x,y in zip(m,q))
               +m2*m2-4*m2*mq+2*q2*m2+2*mq*mq)
        trat=L*sum(x*y*y for x,y in zip(m,t))-mt*mt
        inc("S4",sum(v*v for v in da),tra*tra+2*tra2,N*prob_num)
        inc("ST2",sum(v*y*y for v,y in zip(da,t)),tra*t2+2*trat,N*prob_num)
        inc("V4",sum(v*v for v in db),trb*trb+2*trb2,N*prob_num)
        if k<N:
            # For a not-copied representative pair, source indices k,N
            # are in view 1 and view 2. D=(U_k-U_N).
            ai,aj=da[k],da[N]
            aij=-m[k]*m[N]
            inc("SD2",L*L*(ai+aj),2*L*L*(tra+ai+aj-2*aij),
                (N-k)*prob_num)
        for idx,count in ((0,k),(k,N-k)):
            if count==0:
                continue
            # y is integer-scale L times the centered evaluation row.
            y=[(L if i==idx else 0)-v for i,v in enumerate(m)]
            yy=sum(v*v for v in y)
            ty=sum(v*a for v,a in zip(y,t))
            inc("Y4",sum(v**4 for v in y),3*yy*yy,count*prob_num)
            inc("TY3",sum(a*v**3 for v,a in zip(y,t)),3*yy*ty,count*prob_num)
    den=L**4*dn**N*N
    return {name:(Q(x,den),Q(y,den)) for name,(x,y) in out.items()}

def small_exact_check():
    # Check the scalar moment engine against complete probability enumeration
    # at n=2 and rho=3/4, for two equal-variance laws with different fourth moments.
    n=2
    alpha=Q(3,4)
    m=moments(n,alpha)
    cases=[((-1,1),(Q(1,2),Q(1,2))),
           ((-2,0,2),(Q(1,8),Q(3,4),Q(1,8)))]
    for vals,probs in cases:
        assert sum(z*p for z,p in zip(vals,probs))==0
        v=sum(z*z*p for z,p in zip(vals,probs))
        m4=sum(z**4*p for z,p in zip(vals,probs))
        direct={name:Q(0) for name in m}
        probtot=Q(0)
        for mask in product((0,1),repeat=n):
            pr=alpha**sum(mask)*(1-alpha)**(n-sum(mask))
            for inds in product(range(len(vals)),repeat=2*n-sum(mask)):
                k=0
                mass=pr
                x=[]
                y=[]
                for keep in mask:
                    z=inds[k]
                    k+=1
                    mass*=probs[z]
                    x.append(vals[z])
                    if keep:
                        y.append(vals[z])
                    else:
                        zz=inds[k]
                        k+=1
                        mass*=probs[zz]
                        y.append(vals[zz])
                mean=Q(sum(x)+sum(y),2*n)
                a=[u-mean for u in x]
                b=[u-mean for u in y]
                S2=sum(u*u for u in a+b)/(2*n)
                T=sum(a)/n
                V2=sum(u*u for u in a)/n
                D=x[0]-y[0]
                ds=dict(S4=S2*S2,ST2=S2*T*T,SD2=S2*D*D,
                        V4=V2*V2,Y4=a[0]**4,TY3=T*a[0]**3)
                probtot+=mass
                for name,z in ds.items():
                    direct[name]+=mass*z
        assert probtot==1
        for name,(b4,b22) in m.items():
            assert direct[name]==b4*m4+b22*v*v,(name,direct[name],b4*m4+b22*v*v)

def hadamard_checks(q):
    # Sufficient Paley Type I checks on the generating character/correlation;
    # the algebraic construction avoids ever materializing a 10000^2 table.
    assert q%4==3 and all(q%d for d in range(2,isqrt(q)+1))
    squares={x*x%q for x in range(1,q)}
    chi=[0]+[1 if x in squares else -1 for x in range(1,q)]
    assert sum(chi)==0 and all(chi[q-x]==-chi[x] for x in range(1,q))
    corr=[sum(chi[x]*chi[(x+shift)%q] for x in range(q)) for shift in range(q)]
    assert corr==[q-1]+[-1]*(q-1)

if __name__ == "__main__":
    small_exact_check()
    hadamard_checks(19)
    hadamard_checks(499)
    assert (19+1)*(499+1)==10000
    N=128
    alpha=Q(199,200)
    lam=Q(1,20)
    moment= moments(N,alpha)
    W2=W2p=W4=W4p=point(Q(0))
    for j in range(1,9):
        t=Q(5*j,8)
        p=exp_negative(t*t/2)
        pp=exp_negative(t*t)
        # Positive and negative nodes combined; endpoint normal weight halved.
        w_over_p=Q(5,8 if j==8 else 4)
        W2=add(W2,times(p,w_over_p*t*t))
        W2p=add(W2p,times(pp,w_over_p*t*t))
        W4=add(W4,times(p,w_over_p*t**4))
        W4p=add(W4p,times(pp,w_over_p*t**4))
    coor=[]
    sphere=[]
    for idx in (0,1):
        ci=add(
            point(-(1-lam)*moment["SD2"][idx]/4),
            times(sub(times(sub(W2,W2p),moment["S4"][idx]),
                      times(W2,moment["ST2"][idx])),lam*N))
        si=times(
            sub(add(times(sub(W4,W4p),moment["Y4"][idx]/12),
                    times(W4,moment["V4"][idx]/4)),
                times(W4,moment["TY3"][idx]/3)),lam*N)
        coor.append(ci)
        sphere.append(si)
    assert coor[0][0] > Q(79,1000)
    assert coor[1][0] > 10
    assert sphere[0][0] > 3
    assert sphere[1][0] > 11
    print("PASS: complete small-law enumeration (two distributions).")
    print("PASS: normalized Paley factor characters verified exactly, orders 20 and 500.")
    for name,(a,b) in moment.items():
        print(name,"m4",show(point(a)),"v^2",show(point(b)))
    print("coordinate m4 coefficient",show(coor[0]))
    print("coordinate variance^2 coefficient",show(coor[1]))
    print("sphere-integrand m4 coefficient",show(sphere[0]))
    print("sphere-integrand variance^2 coefficient",show(sphere[1]))
    print("PASS: the three nonconstant quartic coefficients are strictly positive.")


    assert coor[0][1]+coor[1][1]+3*sphere[0][1]+2*sphere[1][1]<44
    assert Q(40000)*4**6*Q(4,3)<3*10**8
    assert 2*3*10**8*Q(1,10**10) < Q(11,16)
    print("PASS: explicit full-rank radius comparison inequalities.")

