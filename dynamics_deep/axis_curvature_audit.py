#!/usr/bin/env python3
"""Pure-B ReLU axis curvature: exact local quadratic coefficient and SGD excitation."""
import argparse
from pathlib import Path
import experiment as ex
import numpy as np


def audit(seed):
    p=ex.params("relu_generic",seed)
    p[0][0]=0.0
    raw,cache=ex.forward("relu_generic",p,cache=True)
    _,t1,_,t2,_,w2,w3=cache
    t1,t2=t1[:ex.K],t2[:ex.K]
    pf1,pf2=t1>0,t2>0
    jac=pf1[:,:,None]*w2[None,:,:]
    jac=jac@(pf2[:,:,None]*w3[None,:,:])
    u=raw-raw.mean(axis=0)
    inv=np.linalg.solve(u.T@u/ex.N,np.eye(ex.D))
    m=jac.mean(axis=0)
    r=jac-m[None,:,:]
    b=(ex.BETA-ex.ALPHA)*m@inv@m.T + (ex.BETA*(1-ex.ALPHA))*np.mean(
        (r@inv)@r.transpose(0,2,1),axis=0)
    b=(b+b.T)/(2*ex.D)
    eig,v=np.linalg.eigh(b)
    neg=eig<-1e-10
    f=raw[:ex.K]
    delta=(f[:,None,:]-f[None,:,:])@inv
    g1=np.einsum("bid,bcd->bci",jac,delta)
    g2=np.einsum("cid,bcd->bci",jac,delta)
    law=np.eye(ex.K)*ex.BETA/ex.K+np.ones((ex.K,ex.K))*(1-ex.BETA)/(ex.K**2)
    g11=np.einsum("bc,bci,bcj->ij",law,g1,g1)
    g22=np.einsum("bc,bci,bcj->ij",law,g2,g2)
    g12=np.einsum("bc,bci,bcj->ij",law,g1,g2)
    covariance=(g11+g22-ex.ALPHA*(g12+g12.T))/(ex.BATCH*ex.D**2)
    cov_trace=np.trace(covariance)
    neg_trace=np.trace(v[:,neg].T@covariance@v[:,neg])
    # Exact ReLU cell radius along most negative eigenvector for all A and B.
    direction=v[:,0]
    s1=ex.A_CONT[:,None,None]*np.broadcast_to(direction[None,None,:],(1,ex.K,ex.WIDTH))
    s2=ex.A_CONT[:,None,None]*((pf1*direction)@w2)[None,:,:]
    t1b=np.broadcast_to(t1,(ex.M,ex.K,ex.WIDTH))
    t2b=np.broadcast_to(t2,(ex.M,ex.K,ex.WIDTH))
    with np.errstate(divide="ignore",invalid="ignore"):
        roots1=np.abs(t1b[np.abs(s1)>0]/s1[np.abs(s1)>0])
        roots2=np.abs(t2b[np.abs(s2)>0]/s2[np.abs(s2)>0])
    radius=min(roots1.min(initial=np.inf),roots2.min(initial=np.inf))
    t=min(radius/4,0.003)
    center=ex.objective(raw)[0]
    v0=float(eig[0])
    v1=None
    err=None
    if t>1e-7:
        pp=[x.copy() for x in p]
        pm=[x.copy() for x in p]
        pp[0][0]+=t*direction
        pm[0][0]-=t*direction
        fp=ex.objective(ex.forward("relu_generic",pp))[0]
        fm=ex.objective(ex.forward("relu_generic",pm))[0]
        v1=((fp+fm)/2-center)/t**2
        # A finite step is not the infinitesimal coefficient. On this exact
        # ReLU cell C(t)=C+t²D and K(t)=βC+t²S. Cross-check the finite-step value
        # at the actual radius against the exact resolvent, without truncating.
        q=np.einsum("i,bid->bd",direction,jac)
        qm=q.mean(axis=0)
        qr=q-qm
        dc=q.T@q/ex.K
        ds=ex.ALPHA*np.outer(qm,qm)+ex.ALPHA*ex.BETA*(qr.T@qr)/ex.K
        c=u.T@u/ex.N
        finite_exact=float(np.trace(np.linalg.solve(c+t*t*dc,ex.BETA*dc-ds))/ex.D)
        err=abs(v1-finite_exact)
        if err>1e-7:
            raise AssertionError((seed,t,v0,v1,finite_exact,err))
    else:
        finite_exact=None
    return dict(seed=seed,n_negative_eigenvalues=int(neg.sum()),min_quadratic_coefficient=v0,
                local_cell_radius=float(radius),fd_radius=float(t),finite_difference_coefficient=v1,
                exact_finite_radius_coefficient=finite_exact,formula_vs_finite_difference_abs_error=err,noise_trace=float(cov_trace),
                noise_trace_negative_subspace=float(neg_trace),noise_fraction_negative_subspace=float(neg_trace/cov_trace))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for seed in ex.RUN_SEEDS:
        r=audit(seed)
        rows.append(r)
        print(seed, f'negative={r["n_negative_eigenvalues"]}',f'min coeff={r["min_quadratic_coefficient"]:.7f}',
              f'noise fraction={r["noise_fraction_negative_subspace"]:.6f}',
              f'finite difference error={r["formula_vs_finite_difference_abs_error"]}')
    ex.write_csv(a.out/"axis_curvature.csv",rows)
    ex.dump_json(a.out/"curvature_summary.json",dict(n_seeds=len(rows),details=rows))
    print("PASS: local curvature independently checked")


if __name__=="__main__":
    main()

