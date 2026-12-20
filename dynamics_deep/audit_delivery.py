#!/usr/bin/env python3
"""Read-back audit for synthetic dynamics artifacts. No training."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import experiment as ex
import numpy as np


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def read_rows(f):
    with f.open(newline="",encoding="utf-8") as p:
        return list(csv.DictReader(p))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("."))
    p.add_argument("--manifest",type=Path)
    a=p.parse_args()
    root=a.root
    manifest=json.loads((root/"primary"/"run_manifest.json").read_text())
    for f,h in manifest["sha256"].items():
        if sha(root/"primary"/f)!=h:
            raise AssertionError(f"primary manifest differs: {f}")
    design=json.loads((root/"primary"/"design.json").read_text())
    if sha(root/"experiment.py")!=design["source_sha256"]:
        raise AssertionError("source hash differs")
    rows=read_rows(root/"primary"/"endpoints.csv")
    if len(rows)!=64 or not all(r["status"]=="complete" for r in rows):
        raise AssertionError("expected all 64 original trials")
    arr=np.load(root/"primary"/"tables_and_params.npz")
    err_cov=err_loss=err_h=err_link=0.
    for r in rows:
        key=r["arch"]+"__"+r["optimizer"]+"__s"+r["seed"]
        z=arr[key+"__last_available_z"]
        raw=arr[key+"__last_available_raw"]
        p_arrays=[arr[key+f"__coefs_{i}"] for i in range(1 if r["arch"].endswith("linear") else 5)]
        restored=ex.forward(r["arch"],p_arrays)
        err_link=max(err_link,float(np.max(np.abs(raw-restored))))
        cov=z.T@z/ex.N
        err_cov=max(err_cov,float(np.max(np.abs(cov-np.eye(ex.D)))))
        # independent formula rather than calling experiment.measure on same samples.
        x=z.reshape(ex.M,ex.K,ex.D)
        ax=x.mean(axis=1,keepdims=True)
        bx=x.mean(axis=0,keepdims=True)
        interaction=x-ax-bx
        h=np.mean((x-ax)**2)
        v=(1-ex.ALPHA)*np.mean(ax**2)+(1-ex.BETA)*np.mean(bx**2)+(1-ex.BETA*ex.ALPHA)*np.mean(interaction**2)
        err_h=max(err_h,float(abs(h-float(r["last_task_dependent"]))))
        err_loss=max(err_loss,float(abs(v-float(r["last_pop_loss"]))))
    if max(err_cov,err_h,err_loss,err_link)>1e-9:
        raise AssertionError((err_cov,err_h,err_loss,err_link))
    axis=read_rows(root/"axis_control"/"axis_endpoints.csv")
    curvature=read_rows(root/"axis_curvature"/"axis_curvature.csv")
    var=read_rows(root/"axis_variance"/"axis_gradient_variance.csv")
    if len(axis)!=16 or not all(r["status"]=="complete" for r in axis) or len(curvature)!=8 or len(var)!=8:
        raise AssertionError("axis artifact count")
    if not all(float(r["formula_vs_finite_difference_abs_error"])<1e-7 for r in curvature):
        raise AssertionError("curvature verification")
    vsummary=dict(min=float(min(float(r["trace_cov_A_gradient"]) for r in var)),
                  max=float(max(float(r["trace_cov_A_gradient"]) for r in var)))
    extended=read_rows(root/"continuation"/"continuation_endpoints.csv")
    if len(extended)!=16 or not all(r["status"]=="complete" and float(r["resume_raw_max_abs_error"])==0.0 for r in extended):
        raise AssertionError("unselected continuation or exact resumption failed")
    data=dict(primary_status="PASS", primary_count=len(rows),
              max_whitening_matrix_abs_error=err_cov, max_recomputed_loss_abs_error=err_loss,
              max_recomputed_task_var_abs_error=err_h,max_reconstructed_raw_abs_error=err_link,
              axis_count=len(axis),continuation_count=len(extended),axis_variance_trace=vsummary,
              theoretical_scope="finite synthetic white alignment, no SIGReg, no BatchNorm",
              file_sha256={str(f.relative_to(root)):sha(f)
                           for f in sorted(root.rglob("*")) if f.is_file()
                           and f.name not in ("delivery_manifest.json","delivery_audit_console.log")})
    if a.manifest:
        ex.dump_json(a.manifest,data)
    data.pop("file_sha256")
    print(json.dumps(data,indent=2))


if __name__=="__main__":
    main()

