#!/usr/bin/env python3
"""Synthetic paired-refresh representation dynamics. NumPy gradients; no external data."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import helmert
from scipy.special import logsumexp


M, K, D = 32, 8, 4
ALPHA, BETA = 0.97, 0.85
WIDTH = 32
RUN_SEEDS = (1103, 2081, 3109, 4199, 5209, 6287, 7331, 8353)
KINDS = ("linear", "lifted_linear", "relu_generic", "relu_background_init")
SIGMAS = (0.1, 0.4, 1.0)
BATCH, STEPS, LR = 64, 3000, 0.08
EVAL_SEED, EVAL_PER_STATE = 27173, 32
TRACE_EVERY = 25
COND_MAX, COV_TOL = 1.0e10, 1.0e-9
N = M * K

A_CONT = (np.arange(M)-np.mean(np.arange(M)))/np.std(np.arange(M))
B_EMBED = np.sqrt(K)*helmert(K, full=False).T
DCT = np.sqrt(2)*np.cos(np.pi*(np.arange(M)[:,None]+0.5)*np.arange(1,9)[None,:]/M)
A_IDX = np.repeat(np.arange(M), K)
B_IDX = np.tile(np.arange(K), M)
X_BASE = np.column_stack((A_CONT[A_IDX], B_EMBED[B_IDX]))
X_LIFT = np.column_stack((DCT[A_IDX], B_EMBED[B_IDX]))
X_MAP = {"linear": X_BASE, "lifted_linear": X_LIFT,
         "relu_generic": X_BASE, "relu_background_init": X_BASE}
FLOORS = {"linear": (1-ALPHA+(D-1)*(1-BETA))/D,
          "lifted_linear": 1-ALPHA, "relu_generic": 1-ALPHA, "relu_background_init": 1-ALPHA}


class NumericalFailure(Exception):
    pass


def sample_pairs(rng, batch):
    # Each unprimed state is uniform. Each refresh redraws its coordinate independently.
    a = rng.integers(M, size=batch)
    b = rng.integers(K, size=batch)
    ap = np.where(rng.random(size=batch)<ALPHA, a, rng.integers(M, size=batch))
    bp = np.where(rng.random(size=batch)<BETA, b, rng.integers(K, size=batch))
    return a*K+b, ap*K+bp


def exact_linear_term(u):
    z = u.reshape(M,K,D)
    ma = z.mean(axis=1,keepdims=True)
    mb = z.mean(axis=0,keepdims=True)
    mu = z.mean(axis=(0,1),keepdims=True)
    tz = (ALPHA*BETA*z + ALPHA*(1-BETA)*ma
         + (1-ALPHA)*BETA*mb + (1-ALPHA)*(1-BETA)*mu)
    return (z-tz).reshape(N,D)/N


def batch_linear_term(u, pairs):
    i,j = pairs
    pairdiff = u[i]-u[j]
    out = np.zeros_like(u)
    np.add.at(out,i,pairdiff)
    np.add.at(out,j,-pairdiff)
    return out/(2*len(i))


def objective(raw, pairs=None, grad=False):
    u = raw-raw.mean(axis=0)
    c = u.T@u/N
    eig = np.linalg.eigvalsh(c)
    if not np.all(np.isfinite(eig)) or eig[0]<=0 or eig[-1]/eig[0]>COND_MAX:
        raise NumericalFailure(f"raw covariance eigenvalues {eig.tolist()}")
    ci = np.linalg.solve(c, np.eye(D))
    lu = exact_linear_term(u) if pairs is None else batch_linear_term(u, pairs)
    g = u.T@lu
    g = (g+g.T)/2
    loss = np.trace(ci@g)/D
    if grad:
        gu = (2/D)*(lu@ci-u@(ci@g@ci)/N)
        return float(loss),gu-gu.mean(axis=0)
    z = np.linalg.solve(np.linalg.cholesky(c),u.T).T
    return float(loss), z, eig


def params(kind, seed):
    rng = np.random.default_rng(seed)
    p = X_MAP[kind].shape[1]
    if not kind.startswith("relu"):
        return [rng.normal(size=(p,D))/np.sqrt(p)]
    # Same draws for both ReLU initializations. Prompt deliberately changes only W1 scales.
    w1 = np.sqrt(2/p)*rng.normal(size=(p,WIDTH))
    b1 = 0.20*rng.normal(size=WIDTH)
    w2 = np.sqrt(2/WIDTH)*rng.normal(size=(WIDTH,WIDTH))
    b2 = 0.15*rng.normal(size=WIDTH)
    w3 = rng.normal(size=(WIDTH,D))/np.sqrt(WIDTH)
    if kind == "relu_background_init":
        w1[0,:] *= np.sqrt(p)
        w1[1:,:] *= 0.20
    return [w1,b1,w2,b2,w3]


def forward(kind,p,cache=False):
    x=X_MAP[kind]
    if len(p)==1:
        return (x@p[0],(x,)) if cache else x@p[0]
    w1,b1,w2,b2,w3=p
    t1=x@w1+b1
    h1=np.maximum(t1,0)
    t2=h1@w2+b2
    h2=np.maximum(t2,0)
    out=h2@w3
    return (out,(x,t1,h1,t2,h2,w2,w3)) if cache else out


def backward(dy,state):
    if len(state)==1:
        return [state[0].T@dy]
    x,t1,h1,t2,h2,w2,w3=state
    d2=(dy@w3.T)*(t2>0)
    d1=(d2@w2.T)*(t1>0)
    return [x.T@d1,d1.sum(axis=0),h1.T@d2,d2.sum(axis=0),h2.T@dy]


def measure(raw):
    obj,z,eig=objective(raw)
    f=z.reshape(M,K,D)
    ea=f.mean(axis=1,keepdims=True)
    eb=f.mean(axis=0,keepdims=True)
    ef=f.mean(axis=(0,1),keepdims=True)
    sq=lambda x: np.mean(x*x)
    va=sq(ea-ef)
    vb=sq(eb-ef)
    vi=sq(f-ea-eb+ef)
    total=va+vb+vi
    joint=np.max(np.abs(z.T@z/N-np.eye(D)))
    obj2=(1-ALPHA)*va+(1-BETA)*vb+(1-ALPHA*BETA)*vi
    stat=dict(pop_loss=obj, background=float(va), task=float(vb), interaction=float(vi),
              task_dependent=float(vb+vi), var_sum=float(total), whiten_max_abs=float(joint),
              algebra_loss_abs_error=float(abs(obj-obj2)),
              raw_cov_min_eig=float(eig[0]), raw_cov_max_eig=float(eig[-1]),
              raw_cov_cond=float(eig[-1]/eig[0]))
    if joint>COV_TOL or abs(obj-obj2)>COV_TOL:
        raise NumericalFailure(f"whitening/decomposition check: {stat}")
    return stat,z


def eval_ids(seed=EVAL_SEED):
    rng=np.random.default_rng(seed)
    ix=np.repeat(np.arange(N),EVAL_PER_STATE)
    eps=rng.standard_normal((len(ix),D))
    return ix,eps


def noisy_readout(z, evalset):
    ix,eps=evalset
    out={}
    z2=np.sum(z*z,axis=1)
    for sigma in SIGMAS:
        postmax=[]
        hard=[]
        for start in range(0,len(ix),1024):
            ind=ix[start:start+1024]
            y=z[ind]+sigma*eps[start:start+1024]
            dsq=np.sum(y*y,axis=1,keepdims=True)+z2-2*y@z.T
            log_lik=logsumexp((-dsq/(2*sigma**2)).reshape(len(ind),M,K),axis=1)
            pred=log_lik.argmax(axis=1)
            postmax.extend(np.exp(np.max(log_lik,axis=1)-logsumexp(log_lik,axis=1)).tolist())
            hard.extend((pred==B_IDX[ind]).tolist())
        q=np.asarray(postmax).reshape(N,EVAL_PER_STATE)
        h=np.asarray(hard,dtype=float).reshape(N,EVAL_PER_STATE)
        # Rao-Blackwellized population accuracy estimate for X′ label; direct score cross-check.
        suffix=str(sigma).replace(".","p")
        out[f"bayes_sigma_{suffix}"]=(1-BETA)/K+BETA*float(q.mean())
        out[f"bayes_stratified_mc_se_sigma_{suffix}"]=BETA*np.sqrt(
             float(q.var(axis=1,ddof=1).mean())/q.size)
        out[f"direct_bayes_sigma_{suffix}"]=(1-BETA)/K+BETA*float(h.mean())
        out[f"direct_stratified_mc_se_sigma_{suffix}"]=BETA*np.sqrt(
             float(h.var(axis=1,ddof=1).mean())/h.size)
    return out


def verify():
    stats={}
    delta=1.5e-6
    dense=(np.kron(ALPHA*np.eye(M)+(1-ALPHA)*np.ones((M,M))/M,
                   BETA*np.eye(K)+(1-BETA)*np.ones((K,K))/K))
    rng=np.random.default_rng(63091)
    examples=sample_pairs(rng, BATCH)
    maxerr=0.0
    for kind in KINDS:
        p=params(kind,31139)
        raw,cache=forward(kind,p,cache=True)
        u=raw-raw.mean(axis=0)
        derr=float(np.max(np.abs(exact_linear_term(u)-(u-dense@u)/N)))
        maxerr=max(maxerr,derr)
        for name,pairs in [("full",None),("batch",examples)]:
            l,dy=objective(raw,pairs,grad=True)
            gp=backward(dy,cache)
            errs=[]
            for _ in range(5):
                v=[rng.normal(size=x.shape) for x in p]
                vn=np.sqrt(sum(np.vdot(x,x) for x in v))
                v=[x/vn for x in v]
                plus=[x+delta*y for x,y in zip(p,v)]
                minus=[x-delta*y for x,y in zip(p,v)]
                numeric=(objective(forward(kind,plus),pairs)[0]-objective(forward(kind,minus),pairs)[0])/(2*delta)
                analytic=sum(float(np.vdot(a,b)) for a,b in zip(gp,v))
                errs.append(abs(analytic-numeric))
            stats[kind+"_"+name]=max(errs)
            if max(errs)>2.0e-7:
                raise AssertionError((kind,name,errs))
    if maxerr>1e-12:
        raise AssertionError(maxerr)
    stats["operator_vs_dense_max_abs"]=maxerr
    # Constructed pure-A depth-3 ReLU witness in exactly the same architecture.
    w1=np.zeros((X_BASE.shape[1],WIDTH)); w1[0,:M-1]=1
    b1=np.zeros(WIDTH); b1[:M-1]=-A_CONT[:-1]
    w2=np.eye(WIDTH); b2=np.zeros(WIDTH)
    w3=np.zeros((WIDTH,D)); slopes=np.diff(DCT[:,:D],axis=0)/np.diff(A_CONT)[:,None]
    w3[0]=slopes[0]; w3[1:M-1]=np.diff(slopes,axis=0)
    check,z=measure(forward("relu_generic",[w1,b1,w2,b2,w3]))
    if abs(check["pop_loss"]-(1-ALPHA))>1e-12 or check["task_dependent"]>1e-24:
        raise AssertionError(check)
    stats["relu_constructed_witness"]=check
    # Exact linear architecture floor obtained by one A feature and D-1 B coordinates.
    w=np.eye(X_BASE.shape[1],D)
    check,z=measure(forward("linear",[w]))
    if abs(check["pop_loss"]-FLOORS["linear"])>1e-12 or abs(check["task_dependent"]-(D-1)/D)>1e-12:
        raise AssertionError(check)
    stats["linear_constructed_witness"]=check
    stats["whitening_uses_no_ridge"]=True
    return stats


def experiment(kind,optimizer,seed,steps,batch,lr,evalset):
    p=params(kind,seed)
    sampling=np.random.default_rng(np.random.SeedSequence([38495,seed]))
    result=dict(arch=kind,optimizer=optimizer,seed=seed,status="complete",
                failure_step=None,failure_message=None,loss_floor=FLOORS[kind])
    trace=[]
    z_start=None
    z_end=None
    raw_start=None
    raw_end=None
    begin=time.perf_counter()
    try:
        for step in range(steps+1):
            if step%TRACE_EVERY==0 or step==steps:
                current_raw=forward(kind,p)
                stat,z=measure(current_raw)
                trace.append(dict(arch=kind,optimizer=optimizer,seed=seed,step=step,**stat))
                z_end=z
                raw_end=current_raw
                if step==0:
                    z_start=z.copy()
                    raw_start=current_raw.copy()
            if step==steps:
                break
            raw,state=forward(kind,p,cache=True)
            pairs=None if optimizer=="GD" else sample_pairs(sampling,batch)
            loss,dy=objective(raw,pairs,grad=True)
            gp=backward(dy,state)
            p=[x-lr*g for x,g in zip(p,gp)]
    except (NumericalFailure,np.linalg.LinAlgError,FloatingPointError) as exc:
        result.update(status="failed",failure_step=step,failure_message=str(exc))
    result["train_wall_seconds"]=time.perf_counter()-begin
    arr={}
    if z_start is not None:
        arr["initial_z"]=z_start
        arr["initial_raw"]=raw_start
        for k,v in trace[0].items():
            if k not in ("arch","optimizer","seed","step"):
                result[f"initial_{k}"]=v
        for k,v in noisy_readout(z_start,evalset).items():
            result[f"initial_{k}"]=v
    if z_end is not None:
        arr["last_available_z"]=z_end
        arr["last_available_raw"]=raw_end
        for k,v in trace[-1].items():
            if k not in ("arch","optimizer","seed","step"):
                result[f"last_{k}"]=v
        result["last_available_step"]=trace[-1]["step"]
        result["excess_above_arch_floor"]=trace[-1]["pop_loss"]-FLOORS[kind]
        result["max_whiten_error"]=max(r["whiten_max_abs"] for r in trace)
        result["min_raw_cov_eig_on_checkpoints"]=min(r["raw_cov_min_eig"] for r in trace)
        result["max_raw_cov_cond_on_checkpoints"]=max(r["raw_cov_cond"] for r in trace)
        late=[r for r in trace if r["step"]>=0.9*steps] or trace[-1:]
        result["late_window_n"]=len(late)
        for k in ("pop_loss","task_dependent"):
            vals=[r[k] for r in late]
            result[f"late_{k}_mean"]=float(np.mean(vals))
            result[f"late_{k}_sd"]=float(np.std(vals))
        for k,v in noisy_readout(z_end,evalset).items():
            result[f"last_{k}"]=v
    for j,x in enumerate(p):
        arr[f"coefs_{j}"]=x
    return result,trace,arr


def dump_json(p,x):
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def write_csv(path,rows):
    if not rows:
        return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fields)
        w.writeheader()
        w.writerows(rows)


REPORT_METRICS=("initial_pop_loss","last_pop_loss","excess_above_arch_floor",
                "initial_task_dependent","last_background","last_task","last_interaction","last_task_dependent",
                "late_pop_loss_mean","late_pop_loss_sd","late_task_dependent_mean","late_task_dependent_sd",
                "last_bayes_sigma_0p1","last_bayes_sigma_0p4","last_bayes_sigma_1p0")


def aggregate(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[(r["arch"],r["optimizer"])].append(r)
    summary=[]
    pairs=[]
    pd=[]
    for kind in KINDS:
        users={}
        for opt in ("GD","SGD"):
            values=groups[(kind,opt)]
            if not values:
                continue
            good=[r for r in values if r["status"]=="complete"]
            row=dict(arch=kind,optimizer=opt,n_requested=len(values),
                     n_complete=len(good),loss_floor=FLOORS[kind])
            if len(good):
                for key in REPORT_METRICS:
                    v=np.asarray([r[key] for r in good])
                    for agg,fn in (("mean",np.mean),("std",lambda y: np.std(y,ddof=1) if len(y)>1 else 0.),
                                   ("min",np.min),("max",np.max)):
                        row[f"{key}_{agg}"]=float(fn(v))
            summary.append(row)
            users[opt]={r["seed"]:r for r in good}
        if len(users)!=2:
            continue
        first=len(pairs)
        for s in sorted(set(users["GD"])&set(users["SGD"])):
            row=dict(arch=kind,seed=s)
            for k in REPORT_METRICS:
                row[k]=users["SGD"][s][k]-users["GD"][s][k]
            pairs.append(row)
        subset=pairs[first:]
        if not subset:
            continue
        row=dict(arch=kind,n_pairs=len(subset),sign_convention="SGD minus GD")
        for k in REPORT_METRICS:
            v=np.asarray([r[k] for r in subset])
            row[k+"_mean"]=float(np.mean(v))
            row[k+"_std"]=float(np.std(v,ddof=1) if len(v)>1 else 0.)
            row[k+"_min"]=float(np.min(v))
            row[k+"_max"]=float(np.max(v))
        pd.append(row)
    return summary,pairs,pd


def provenance(out):
    source=Path(__file__).resolve()
    file=hashlib.sha256(source.read_bytes()).hexdigest()
    return dict(python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__,
                platform=platform.platform(),source_sha256=file)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--validate-only",action="store_true")
    p.add_argument("--steps",type=int)
    p.add_argument("--batch",type=int)
    p.add_argument("--lr",type=float)
    args=p.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    check=verify()
    dump_json(out/"validation.json",check)
    if args.validate_only:
        print(json.dumps(check,indent=2,allow_nan=False))
        return
    steps=args.steps if args.steps is not None else (600 if args.pilot else STEPS)
    batch=args.batch if args.batch is not None else BATCH
    lr=args.lr if args.lr is not None else LR
    seeds=(20111,20939) if args.pilot else RUN_SEEDS
    controls=eval_ids()
    design=dict(M=M,K=K,d=D,alpha=ALPHA,beta=BETA,widths=[WIDTH,WIDTH],architectures=list(KINDS),
                optimizers=["GD","SGD"],loss="expected squared whitened pair distance / (2*d)",
                loss_floors=FLOORS,full_input_bayes=(1-BETA)/K+BETA,chance=1/K,
                batch=batch,steps=steps,lr=lr,seed_list=seeds,trace_every=TRACE_EVERY,
                readout_noise_sds=SIGMAS,eval_seed=EVAL_SEED,eval_draws_per_state=EVAL_PER_STATE,
                raw_condition_failure_threshold=COND_MAX,whiten_error_tolerance=COV_TOL,
                data="uniform finite refresh world; no external data, no true task labels in training",
                stage="pilot" if args.pilot else "primary")
    dump_json(out/"design.json",{**design,**provenance(out)})
    result,trace,arr=[],[],{}
    for kind in KINDS:
        for seed in seeds:
            for opt in ("GD","SGD"):
                row,z,arrays=experiment(kind,opt,seed,steps,batch,lr,controls)
                result.append(row)
                trace.extend(z)
                for key,value in arrays.items():
                    arr[f"{kind}__{opt}__s{seed}__{key}"]=value
                print(f'{kind:>21s} {opt} s={seed}: {row["status"]} '
                      f'L={row.get("last_pop_loss",float("nan")):.8f} '
                      f'H={row.get("last_task_dependent",float("nan")):.8f} '
                      f'Acc[.4]={row.get("last_bayes_sigma_0p4",float("nan")):.8f} '
                      f'train={row["train_wall_seconds"]:.1f}s',flush=True)
                write_csv(out/"endpoints.csv",result)
    write_csv(out/"traces.csv",trace)
    summ,pairs,pd=aggregate(result)
    write_csv(out/"summary.csv",summ)
    write_csv(out/"paired_deltas.csv",pairs)
    write_csv(out/"paired_summary.csv",pd)
    np.savez_compressed(out/"tables_and_params.npz",**arr)
    dump_json(out/"run_manifest.json",dict(n_run=len(result),n_completed=sum(r["status"]=="complete" for r in result),
              n_failed=sum(r["status"]=="failed" for r in result),step_counts=steps,
              test_data=dict(noise_per_state=EVAL_PER_STATE,seed=EVAL_SEED),
              sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest()
                      for f in sorted(out.iterdir()) if f.is_file() and f.name not in ("run.log","run_manifest.json")}))
    print(f"Finished {len(result)} runs",flush=True)


if __name__=="__main__":
    main()

