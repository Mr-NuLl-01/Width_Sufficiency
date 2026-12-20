#!/usr/bin/env python3
"""Finite-horizon control for genuine *contiguous* blocks (not a mixing proof)."""
from pathlib import Path
import argparse,csv,json
import numpy as np
from scipy.special import ndtr

ap=argparse.ArgumentParser()
ap.add_argument("--out",type=Path,required=True)
out=ap.parse_args().out.resolve()
out.mkdir(parents=True,exist_ok=True)
alpha,beta,n=.9,.6,8
pA,pB=(1+alpha)/2,(1+beta)/2
gap=alpha-beta
rho=alpha*beta
m=(alpha+beta)/2
nu=(1+rho)/2
kappa=m/(1-rho)
v_lr=nu+2*m*m/(1-rho)
analytic_var=v_lr/(2*n*gap)
c=np.sqrt(nu/(2*n*gap))
analytic_acc=.5+beta*np.arctan(np.sqrt(analytic_var)/c)/np.pi
eta_list=(.06,.03,.015,.0075)
horizon_factor=45.0
base_seed=2026122003
per_cohort=128
names=("background axis","task axis","uniform")
cohort=np.repeat(names,per_cohort)
N=cohort.size
seeds=np.random.SeedSequence(base_seed).spawn(len(eta_list))
end,summary,trace=[],[],[]
for eta,ss in zip(eta_list,seeds):
    rng=np.random.default_rng(ss)
    theta=np.concatenate((np.zeros(per_cohort),np.full(per_cohort,-np.pi/2),
                         rng.uniform(-np.pi/2,np.pi/2,per_cohort)))
    theta0=theta.copy()
    D=rng.choice(np.array([-1,1]),size=N)
    D0=D.copy()
    steps=int(np.ceil(horizon_factor/(eta*gap)))
    checks={0,steps//4,steps//2,3*steps//4,steps}
    for step in range(steps+1):
        if step in checks:
            for group in names:
                keep=cohort==group
                trace.append((eta,step,group,
                              np.mean(theta[keep]**2)/eta,
                              np.mean(np.abs(theta[keep])>np.pi/4)))
        if step==steps:break
        U=np.where(rng.random((n,N))<pA,1,-1)
        V=np.where(rng.random((n,N))<pB,1,-1)
        cum=np.cumprod(U*V,axis=0)
        D_prev=np.concatenate((D[None,:],D[None,:]*cum[:-1,:]),axis=0)
        gs=((V-U).mean(axis=0)*np.sin(2*theta)+(D_prev*(U+V)).mean(axis=0)*np.cos(2*theta))/2
        assert np.max(np.abs(gs))<=1+1e-15
        D*=cum[-1,:]
        theta+=np.arctan(eta*gs)
        theta=(theta+np.pi/2)%np.pi-np.pi/2
    z=(theta+eta*kappa/n*D*np.cos(2*theta)+np.pi/2)%np.pi-np.pi/2
    sigma=c*np.sqrt(eta)
    A,B=np.cos(theta),np.sin(theta)
    oracle=.5+beta*(ndtr(np.abs(B)/sigma)-.5)
    ae=.5*(ndtr(-(A+B)/sigma)+ndtr(-(A-B)/sigma))
    feasible=np.maximum(.5,oracle-beta*ae)
    for j in range(N):
        end.append((eta,steps,cohort[j],j,theta0[j],D0[j],theta[j],D[j],
                    z[j],theta[j]/np.sqrt(eta),z[j]/np.sqrt(eta),oracle[j],feasible[j],ae[j]))
    for group in names+("pooled",):
        keep=cohort==group if group!="pooled" else np.ones(N,dtype=bool)
        x,zs=theta[keep]/np.sqrt(eta),z[keep]/np.sqrt(eta)
        err=lambda f: float(np.std(f,ddof=1)/np.sqrt(f.size))
        summary.append((eta,steps,group,np.sum(keep),np.mean(x*x),err(x*x),
                        np.mean(zs*zs),err(zs*zs),np.mean(oracle[keep]),
                        np.mean(feasible[keep]),err(feasible[keep]),
                        np.mean(np.abs(theta[keep])>np.pi/4)))
    q=summary[-1]
    print(f"eta={eta:.5f}, steps={steps}: raw E[u²]={q[4]:.7f}; corrected E[u²]={q[6]:.7f}; "
          f"noisy readout=[{q[9]:.7f},{q[8]:.7f}]")
for fname,columns,rows in (
    ("endpoints.csv",["eta","steps","cohort","chain_id","theta0","D0","theta_end","D_end",
                      "corrected_angle","theta_over_sqrt_eta","corrected_over_sqrt_eta",
                      "oracle_accuracy","feasible_lower","bg_error"],end),
    ("summary.csv",["eta","steps","cohort","replicas","raw_2nd_moment","raw_se","corrected_2nd_moment",
                    "corrected_se","oracle_acc","attainable_acc","attainable_se","fraction_far"],summary),
    ("time_checks.csv",["eta","step","cohort","raw_2nd_moment","fraction_far"],trace)
):
    with (out/fname).open("w",newline="") as f:
        w=csv.writer(f);w.writerow(columns);w.writerows(rows)
config={"alpha":alpha,"beta":beta,"n":n,"eta":eta_list,"horizon_ceil":f"{horizon_factor}/(eta*gap)",
        "fixed_seed":base_seed,"cohorts":names,"per_cohort":per_cohort,
        "sampling":"one continuous sign-refresh sequence per replica; do not restart between steps",
        "independent_oracle_reference_same_noise":.5+beta/4,"noise_coefficient_c":c,
        "theoretical_long_run_pair_variance":v_lr,
        "limiting_gaussian_variance_reference":analytic_var,
        "theoretical_noisy_readout_limit":analytic_acc,
        "scope":"finite-horizon control only, not asymptotic mixing evidence"}
(out/"design.json").write_text(json.dumps(config,indent=2)+"\n")
print(f"Limiting Gaussian variance (reference)={analytic_var:.12f}; accuracy={analytic_acc:.12f}")
print(f"PASS: {len(end)} predeclared independent-chain endpoint records and {len(trace)} time checks.")

