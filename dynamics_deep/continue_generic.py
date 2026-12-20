#!/usr/bin/env python3
"""Unselected 4x horizon continuation from the frozen primary ReLU-generic runs."""
import argparse
import csv
import json
from pathlib import Path

import experiment as ex
import numpy as np


def audit_snapshot(kind,p,step):
    raw,c=ex.forward(kind,p,cache=True)
    stat,z=ex.measure(raw)
    _,dy=ex.objective(raw,None,grad=True)
    gp=ex.backward(dy,c)
    a=z.reshape(ex.M,ex.K,ex.D).mean(axis=1)
    b=z.reshape(ex.M,ex.K,ex.D).mean(axis=0)
    eig_a=np.linalg.eigvalsh(a.T@a/ex.M)[::-1]
    eig_b=np.linalg.eigvalsh(b.T@b/ex.K)[::-1]
    return dict(step=step,**stat,full_param_grad_norm=float(np.sqrt(sum(np.vdot(g,g) for g in gp))),
                **{f"A_energy_eig_{i+1}":float(x) for i,x in enumerate(eig_a)},
                **{f"B_energy_eig_{i+1}":float(x) for i,x in enumerate(eig_b)}),z


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--source",type=Path,default=Path("primary"))
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--end",type=int,default=12000)
    a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((a.source/"design.json").read_text(encoding="utf-8"))
    start=cfg["steps"]
    if a.end<=start:
        raise ValueError("continuation must extend the horizon")
    kind="relu_generic"
    seeds=cfg["seed_list"]
    expected={}
    with (a.source/"endpoints.csv").open(newline="",encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            if row["arch"]==kind:
                expected[(int(row["seed"]),row["optimizer"])]=row
    dat=np.load(a.source/"tables_and_params.npz")
    outputs={}
    trace=[]
    endpoints=[]
    ex.dump_json(a.out/"continuation_design.json",dict(origin="all primary ReLU generic runs; no seed filtering",
                  start_step=start,end_step=a.end,seed_list=seeds,
                  original_lr=cfg["lr"],original_batch=cfg["batch"],
                  source_experiment=ex.provenance(a.out)))
    for seed in seeds:
        for opt in ("GD","SGD"):
            old=expected[(seed,opt)]
            if old["status"]!="complete":
                raise AssertionError(f"no legitimate {start} checkpoint for {seed} {opt}: {old}")
            name=f"{kind}__{opt}__s{seed}"
            p=[dat[name+f"__coefs_{i}"].copy() for i in range(5)]
            prior_raw=dat[name+"__last_available_raw"]
            r=dict(seed=seed,optimizer=opt,status="complete")
            resume_err=np.max(np.abs(prior_raw-ex.forward(kind,p)))
            if resume_err>1e-10:
                raise AssertionError((seed,opt,resume_err))
            r["resume_raw_max_abs_error"]=float(resume_err)
            stream=np.random.default_rng(np.random.SeedSequence([38495,seed]))
            if opt=="SGD":
                for _ in range(start):
                    ex.sample_pairs(stream,cfg["batch"])
            last=None
            z=None
            try:
                for n in range(start,a.end+1):
                    if n%100==0 or n==a.end:
                        last,z=audit_snapshot(kind,p,n)
                        trace.append(dict(seed=seed,optimizer=opt,**last))
                        if n==start:
                            r.update({"resume_"+k:v for k,v in last.items()})
                            r.update({"resume_"+k:v for k,v in ex.noisy_readout(z,ex.eval_ids()).items()})
                    if n==a.end:
                        break
                    raw,cache=ex.forward(kind,p,cache=True)
                    pair=None if opt=="GD" else ex.sample_pairs(stream,cfg["batch"])
                    _,dy=ex.objective(raw,pair,grad=True)
                    gs=ex.backward(dy,cache)
                    p=[w-cfg["lr"]*g for w,g in zip(p,gs)]
            except (ex.NumericalFailure,np.linalg.LinAlgError,FloatingPointError) as exc:
                r.update(status="failed",fail_step=n,failure_message=str(exc))
            if last is not None:
                r.update({"last_"+k:v for k,v in last.items()})
                r.update({"last_"+k:v for k,v in ex.noisy_readout(z,ex.eval_ids()).items()})
                outputs[name+"__last_z"]=z
                for i,v in enumerate(p):
                    outputs[name+f"__coefs_{i}"]=v
            endpoints.append(r)
            ex.write_csv(a.out/"continuation_endpoints.csv",endpoints)
            print(f'{opt} {seed} {r["status"]} L: {r.get("resume_pop_loss"):.8f} -> {r.get("last_pop_loss"):.8f} '
                  f'H: {r.get("resume_task_dependent"):.8f} -> {r.get("last_task_dependent"):.8f} '
                  f'A eig3: {r.get("resume_A_energy_eig_3"):.5g} -> {r.get("last_A_energy_eig_3"):.5g}',flush=True)
    ex.write_csv(a.out/"continuation_traces.csv",trace)
    np.savez_compressed(a.out/"continued_params.npz",**outputs)
    stats=dict(n_unfiltered=len(endpoints),n_complete=sum(r["status"]=="complete" for r in endpoints))
    for opt in ("GD","SGD"):
        rs=[x for x in endpoints if x["optimizer"]==opt and x["status"]=="complete"]
        stats[opt]={k:dict(mean=float(np.mean([x[k] for x in rs])),
                         min=float(np.min([x[k] for x in rs])),
                         max=float(np.max([x[k] for x in rs]))) for k in rs[0]
                         if k.startswith(("resume_","last_"))}
    ex.dump_json(a.out/"continuation_summary.json",stats)
    print(f'Continuation finished: {stats["n_complete"]}/{stats["n_unfiltered"]} complete')


if __name__=="__main__":
    main()

