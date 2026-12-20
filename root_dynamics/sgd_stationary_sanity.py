#!/usr/bin/env python3
"""Finite-horizon check of a *proved* stationary small-step limit.
All model parameters, horizons, cohorts, seed and readout scales are fixed below.
No assertion of stationarity is made from the simulated endpoints.
"""
from argparse import ArgumentParser
from pathlib import Path
import csv
import json
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr

parser=ArgumentParser()
parser.add_argument("--out",type=Path,required=True)
out=parser.parse_args().out.resolve()
out.mkdir(parents=True,exist_ok=True)

alpha,beta,n=0.9,0.6,8
gap=alpha-beta
nu=(1+alpha*beta)/2
eta_list=(.12,.06,.03,.015,.0075)
base_seed=2026122002
per_cohort=192
names=("background axis","task axis","uniform")
cohort=np.repeat(names,per_cohort)
steps_times_gap=70.0
ou_var=nu/(2*n*gap)
noise_scale=np.sqrt(ou_var)
ou_acc=.5+(beta/np.pi)*np.arctan(np.sqrt(ou_var)/noise_scale)
pA=(1+alpha)/2
pB=(1+beta)/2
p=np.array([pA*(1-pB),(1-pA)*pB,nu/2,nu/2])
assert abs(p.sum()-1)<1e-15
assert abs(p[1]-p[0]+gap/2)<1e-15
streams=np.random.SeedSequence(base_seed).spawn(len(eta_list))

def mean_se(x):
    return float(np.mean(x)),float(np.std(x,ddof=1)/np.sqrt(x.shape[0]))

rows=[]
original=[]
trajectory=[]
for eta,stream in zip(eta_list,streams):
    rng=np.random.default_rng(stream)
    theta=np.concatenate((np.zeros(per_cohort),np.full(per_cohort,-np.pi/2),
                          rng.uniform(-np.pi/2,np.pi/2,per_cohort)))
    theta0=theta.copy()
    steps=int(np.ceil(steps_times_gap/(eta*gap)))
    checkpoints={0,steps//4,steps//2,3*steps//4,steps}
    for step in range(steps+1):
        if step in checkpoints:
            for x in names:
                z=theta[cohort==x]
                trajectory.append((eta,step,x,float(np.mean(z*z)/eta),
                                    float(np.mean(np.abs(z)>np.pi/4))))
        if step==steps: break
        counts=rng.multinomial(n,p,size=theta.size)
        gs=(counts[:,1]-counts[:,0])*np.sin(2*theta)+(counts[:,2]-counts[:,3])*np.cos(2*theta)
        theta+=np.arctan(eta*gs/n)
        theta=(theta+np.pi/2)%np.pi-np.pi/2
    sigma=noise_scale*np.sqrt(eta)
    ua,ub=np.cos(theta),np.sin(theta)
    oracle=.5+beta*(ndtr(np.abs(ub)/sigma)-.5)
    abg_error=.5*(ndtr(-(ua+ub)/sigma)+ndtr(-(ua-ub)/sigma))
    attainable=np.maximum(.5,oracle-beta*abg_error)
    for j in range(theta.size):
        original.append((eta,steps,cohort[j],j,theta0[j],
                         theta[j],theta[j]/np.sqrt(eta),
                         oracle[j],attainable[j],abg_error[j]))
    for x in names+("pooled",):
        keep=cohort==x if x!="pooled" else np.ones_like(theta,dtype=bool)
        scaled=theta[keep]/np.sqrt(eta)
        ex2,ex2se=mean_se(scaled**2)
        au,ause=mean_se(oracle[keep])
        al,alse=mean_se(attainable[keep])
        rows.append((eta,steps,x,np.sum(keep),float(np.mean(scaled)),
                     ex2,ex2se,au,ause,al,alse,
                     float(np.mean(np.abs(theta[keep])>np.pi/4))))
    print(f"eta={eta:.5f} Nsteps={steps} E[u²]={rows[-1][5]:.6f} "
          f"accuracy=[{rows[-1][9]:.6f},{rows[-1][7]:.6f}]")
for path,header,data in (
    ("smallstep_endpoints.csv",["eta","steps","cohort","chain_id","theta_initial",
       "theta_end","u_end","oracle_noisy_accuracy","attainable_lower","bg_error"],original),
    ("smallstep_summary.csv",["eta","steps","cohort","n_chains","mean_scaled_theta",
       "mean_scaled_theta_squared","se_second_moment","oracle_accuracy","oracle_se",
       "accuracy_lower","lower_se","fraction_far"],rows),
    ("smallstep_time_checks.csv",["eta","step","cohort","second_moment_scaled_theta","fraction_far"],trajectory),
):
    with (out/path).open("w",newline="") as f:
        w=csv.writer(f); w.writerow(header);w.writerows(data)
meta={"alpha":alpha,"beta":beta,"n":n,"gap":gap,"nu":nu,
      "seed":base_seed,"replicas_per_start":per_cohort,"starts":names,"etas":eta_list,
      "horizon_ceil":f"{steps_times_gap}/(gap*eta)",
      "analytic_limit_second_moment":ou_var,"c_noise_ratio":noise_scale,
      "analytic_limit_next_label_accuracy":ou_acc,"scope":"finite-time sanity check, not a stationarity test",
      "runtime":platform.python_version(),"numpy":np.__version__}
(out/"smallstep_design.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2)+"\n")

plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
                     "axes.spines.right":False,"pdf.fonttype":42,"svg.fonttype":"none"})
fig,ax=plt.subplots(1,2,figsize=(8.6,2.9),layout="constrained")
colors=("#254878","#AB4F2E","#18776B")
for x,col,sym in zip(names,colors,("o","s","^")):
    d=np.asarray([[r[k] for k in (0,5,6,9,10)] for r in rows if r[2]==x])
    ax[0].errorbar(d[:,0],d[:,1],d[:,2],fmt=sym+"-",color=col,ms=4,lw=1.3,label=x)
    ax[1].errorbar(d[:,0],100*d[:,3],100*d[:,4],fmt=sym+"-",color=col,ms=4,lw=1.3)
ax[0].axhline(ou_var,ls="--",color="#343e48",label="stationary small-step limit")
ax[1].axhline(100*ou_acc,ls="--",color="#343e48")
for j,a in enumerate(ax):
    a.set_xscale("log"); a.invert_xaxis()
    a.set_xticks(eta_list); a.set_xticklabels([f"{v:g}" for v in eta_list])
    a.set_xlabel(r"Fixed step $\eta$ per run")
    a.grid(axis="y",alpha=.25)
    a.set_title(("A   Rescaled angle", "B   Feasible noisy readout")[j],loc="left",fontweight="bold")
ax[0].set_ylabel(r"Endpoint second moment of $\theta/\sqrt{\eta}$")
ax[1].set_ylabel("Next-class accuracy lower bound (%)")
ax[0].legend(frameon=False,fontsize=7.6,loc="best")
fig.savefig(out/"smallstep_sanity.svg")
fig.savefig(out/"smallstep_sanity.pdf")
fig.savefig(out/"smallstep_sanity.png",dpi=220)
print(f"OU analytic prediction: variance={ou_var:.12f}, accuracy={ou_acc:.12f}")
print(f"PASS: {len(original)} independent-chain endpoints, {len(trajectory)} time summaries.")

