#!/usr/bin/env python3
"""Check the mini-batch escape gradient identity on the pure-B ReLU axis."""
import argparse
from pathlib import Path
import experiment as ex
import numpy as np


def audit(seed):
    p=ex.params("relu_generic",seed)
    p[0][0]=0.
    raw,cache=ex.forward("relu_generic",p,cache=True)
    _,t1,_,t2,_,w2,w3=cache
    j=(t1[:ex.K]>0)[:,:,None]*w2[None,:,:]
    j=j@((t2[:ex.K]>0)[:,:,None]*w3[None,:,:])
    u=raw-raw.mean(axis=0)
    inv=np.linalg.solve(u.T@u/ex.N,np.eye(ex.D))
    f=raw[:ex.K]
    delta=(f[:,None,:]-f[None,:,:])@inv
    g1=np.einsum("bid,bcd->bci",j,delta)
    g2=np.einsum("cid,bcd->bci",j,delta)
    law=np.eye(ex.K)*ex.BETA/ex.K+np.ones((ex.K,ex.K))*(1-ex.BETA)/(ex.K**2)
    trace=np.sum(law[...,None]*(g1*g1+g2*g2-2*ex.ALPHA*g1*g2))/(ex.BATCH*ex.D**2)
    lower=(1-ex.ALPHA)*np.sum(law[...,None]*(g1*g1+g2*g2))/(ex.BATCH*ex.D**2)
    if not trace>lower>0:
        raise AssertionError((trace,lower))
    sampling=np.random.default_rng(np.random.SeedSequence([38495,seed]))
    i,jj=ex.sample_pairs(sampling,ex.BATCH)
    b,b2=ex.B_IDX[i],ex.B_IDX[jj]
    a,a2=ex.A_CONT[ex.A_IDX[i]],ex.A_CONT[ex.A_IDX[jj]]
    formula=(a[:,None]*g1[b,b2]-a2[:,None]*g2[b,b2]).mean(axis=0)/ex.D
    _,dy=ex.objective(raw,(i,jj),grad=True)
    direct=ex.backward(dy,cache)[0][0]
    err=float(np.max(np.abs(formula-direct)))
    if err>1e-10:
        raise AssertionError(err)
    draws=16384
    sm=np.zeros(ex.WIDTH)
    ss=0.
    for _ in range(0,draws,512):
        i,jj=ex.sample_pairs(sampling,512*ex.BATCH)
        b,b2=ex.B_IDX[i],ex.B_IDX[jj]
        a,a2=ex.A_CONT[ex.A_IDX[i]],ex.A_CONT[ex.A_IDX[jj]]
        diag=a[:,None]*g1[b,b2]-a2[:,None]*g2[b,b2]
        gg=diag.reshape(512,ex.BATCH,ex.WIDTH).mean(axis=1)/ex.D
        sm+=gg.sum(axis=0)
        ss+=(gg*gg).sum()
    empirical=float(ss/draws-np.dot(sm/draws,sm/draws))
    return dict(seed=seed,batch=ex.BATCH,trace_cov_A_gradient=float(trace),
                trace_cov_lower_bound=float(lower),
                first_batch_norm=float(np.linalg.norm(direct)),
                formula_vs_explicit_backprop_max_abs=err,
                audit_repeated_draws=draws,empirical_cov_trace=empirical,
                empirical_to_exact_ratio=empirical/trace)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for seed in ex.RUN_SEEDS:
        r=audit(seed)
        rows.append(r)
        print(seed, f'trace={r["trace_cov_A_gradient"]:.8g}',
              f'mc/exact={r["empirical_to_exact_ratio"]:.6g}',
              f'identity_err={r["formula_vs_explicit_backprop_max_abs"]:.6g}')
    ex.write_csv(a.out/"axis_gradient_variance.csv",rows)
    ex.dump_json(a.out/"variance_summary.json",dict(n_seeds=len(rows),details=rows))
    print("PASS: exact covariance positive in every seed")


if __name__=="__main__":
    main()

