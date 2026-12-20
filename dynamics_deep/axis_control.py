#!/usr/bin/env python3
"""Shared-class pure-B initialization control. See experiment.py for exact normalization."""
import argparse
import json
from pathlib import Path

import experiment as ex
import numpy as np


def param_norm(p):
    return float(np.sqrt(sum(np.vdot(x,x) for x in p)))


def one(kind,seed,steps,evalset):
    arch="relu_generic"
    p=ex.params(arch,seed)
    p[0][0,:]=0.0    # Exact pure-B functional initialization, not a frozen A row.
    p0=[v.copy() for v in p]
    sampling=np.random.default_rng(np.random.SeedSequence([38495,seed]))
    r=dict(arch="relu_task_axis",optimizer=kind,seed=seed,status="complete")
    trace=[]
    arr={}
    try:
        for step in range(steps+1):
            raw,cache=ex.forward(arch,p,cache=True)
            if step in (0,1) or step%ex.TRACE_EVERY==0 or step==steps:
                stat,z=ex.measure(raw)
                trace.append(dict(optimizer=kind,seed=seed,step=step,**stat,
                                  W_A_norm=float(np.linalg.norm(p[0][0,:])),
                                  param_displacement=param_norm([u-v for u,v in zip(p,p0)])))
                if step==0:
                    r.update({"initial_"+k:v for k,v in stat.items()})
                    r.update({"initial_"+k:v for k,v in ex.noisy_readout(z,evalset).items()})
                    arr["initial_z"]=z.copy()
            if step>=steps:
                break
            pairs=None if kind=="GD" else ex.sample_pairs(sampling,ex.BATCH)
            _,dy=ex.objective(raw,pairs,grad=True)
            gp=ex.backward(dy,cache)
            if step==0:
                r["initial_optimized_sample_gradient_norm"]=param_norm(gp)
                r["initial_sample_grad_A_row_norm"]=float(np.linalg.norm(gp[0][0,:]))
                _,dy_pop=ex.objective(raw,None,grad=True)
                r["initial_full_gradient_norm"]=param_norm(ex.backward(dy_pop,cache))
            p=[x-ex.LR*g for x,g in zip(p,gp)]
    except (ex.NumericalFailure,np.linalg.LinAlgError,FloatingPointError) as exc:
        r.update(status="failed",failure_step=step,failure_message=str(exc))
    if trace:
        r.update({"last_"+k:v for k,v in trace[-1].items() if k not in ("optimizer","seed")})
        r.update({"last_"+k:v for k,v in ex.noisy_readout(z,evalset).items()})
        arr["last_z"]=z
    return r,trace,arr


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=ex.STEPS)
    args=p.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    seeds=ex.RUN_SEEDS
    controls=ex.eval_ids()
    rows=[]
    trace=[]
    arr={}
    ex.dump_json(out/"axis_design.json", dict(kind="axis_control", optimizer=["GD","SGD"],
          experiment_provenance=ex.provenance(out), seeds=seeds, steps=args.steps,
          task_only_fixed_population_loss=1-ex.BETA,lr=ex.LR, batch=ex.BATCH,
          frozen_weights="none",
          initialization="Same ReLU parameters as relu_generic except W1[A_input, :]=0 exactly",
          scope="Independent prespecified stationary-axis control, not typical initialization"))
    for seed in seeds:
        for opt in ("GD","SGD"):
            r,t,aa=one(opt,seed,args.steps,controls)
            trace.extend(t)
            rows.append(r)
            for k,v in aa.items():
                arr[f"{opt}__s{seed}__{k}"]=v
            ex.write_csv(out/"axis_endpoints.csv",rows)
            print(f'{opt} s={seed} {r["status"]} grad_A0={r.get("initial_sample_grad_A_row_norm"):.6e} '
                  f'final W_A={r.get("last_W_A_norm"):.6e} L={r.get("last_pop_loss"):.7f} '
                  f'H={r.get("last_task_dependent"):.7f} Acc.4={r.get("last_bayes_sigma_0p4"):.7f}',flush=True)
    ex.write_csv(out/"axis_traces.csv",trace)
    np.savez_compressed(out/"axis_tables.npz",**arr)
    summary=dict()
    for opt in ("GD","SGD"):
        group=[r for r in rows if r["optimizer"]==opt and r["status"]=="complete"]
        summary[opt]=dict(n_complete=len(group), n_fail=len(seeds)-len(group))
        for k in ("initial_optimized_sample_gradient_norm","initial_sample_grad_A_row_norm",
                  "initial_full_gradient_norm","last_W_A_norm","last_pop_loss","last_background",
                  "last_task_dependent","last_bayes_sigma_0p4"):
            if not group: break
            v=[r[k] for r in group]
            summary[opt][k]=dict(mean=float(np.mean(v)),min=float(min(v)),max=float(max(v)),
                                 sd=float(np.std(v,ddof=1) if len(v)>1 else 0.))
    ex.dump_json(out/"axis_summary.json",summary)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()

