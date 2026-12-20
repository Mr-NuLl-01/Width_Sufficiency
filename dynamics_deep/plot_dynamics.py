#!/usr/bin/env python3
"""Draw manuscript-ready figures from the saved unfiltered experiments."""
import argparse
import csv
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


LABELS={"linear":"Linear, scalar A",
        "lifted_linear":"Linear, lifted A",
        "relu_generic":"ReLU, generic init.",
        "relu_background_init":"ReLU, A-leaning init."}
COLORS={"linear":"#53657A","lifted_linear":"#167A73","relu_generic":"#A14528","relu_background_init":"#3D5CC5"}
MARKERS={"GD":"o","SGD":"^"}


def rows(path):
    with path.open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_series(data, keys, value):
    seq=defaultdict(list)
    for r in data:
        seq[tuple(r[k] for k in keys)].append((int(r["step"]),float(r[value])))
    return {k:np.array(sorted(v)) for k,v in seq.items()}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("."))
    args=p.parse_args()
    root=args.root
    train=rows(root/"primary"/"traces.csv")
    end=rows(root/"primary"/"endpoints.csv")
    axis=rows(root/"axis_control"/"axis_traces.csv")
    opts=["GD","SGD"]
    plt.rcParams.update({"font.size":9.5,"axes.spines.top": False, "axes.spines.right":False,
                         "svg.fonttype":"none","axes.labelsize":10,"axes.titlesize":11,
                         "xtick.labelsize":9,"ytick.labelsize":9})
    fig,ax=plt.subplots(2,2,figsize=(11,7.5),dpi=180)
    fig.subplots_adjust(left=.09,right=.985,top=.875,bottom=.102,wspace=.29,hspace=.38)
    for panel,k,ylabel in [(ax[0,0],"pop_loss","Population alignment loss"),
                          (ax[0,1],"task_dependent","Task-dependent variance $H$")]:
        data=read_series(train,["arch","optimizer","seed"],k)
        for arch,col in COLORS.items():
            for opt in opts:
                vals=[v for ix,v in data.items() if ix[:2]==(arch,opt)]
                t=vals[0][:,0]
                stack=np.stack([v[:,1] for v in vals])
                q1,q2=np.quantile(stack,[.25,.75],axis=0)
                panel.plot(t,stack.mean(axis=0),"-" if opt=="GD" else "--",color=col,lw=1.8)
                if opt=="SGD":
                    panel.fill_between(t,q1,q2,color=col,alpha=.075)
        panel.set(xlabel="Parameter updates",ylabel=ylabel,xlim=(0,3000))
        panel.grid(alpha=.23,lw=.6)
    ax[0,0].axhline(.03,color="#5C5C5C",lw=.65,ls=":")
    ax[0,0].set_title("a   Alignment falls at different rates",loc="left",fontweight="bold")
    ax[0,1].set_title("b   Initialization changes what survives",loc="left",fontweight="bold")
    ax[0,1].set_ylim(-.02,1.03)
    p2=ax[1,0]
    for r in end:
        if r["status"]!="complete":
            raise AssertionError("The specified data have changed: review failures explicitly")
        c=COLORS[r["arch"]]
        p2.scatter(float(r["last_task_dependent"]),float(r["last_bayes_sigma_0p4"]),s=24,
                   marker=MARKERS[r["optimizer"]],edgecolors=c,
                   facecolors=c if r["optimizer"]=="GD" else "none",alpha=.77,lw=.9,zorder=4)
    p2.axhline(.125,ls=":",color="#4A4A4A",lw=.9)
    p2.text(.98,.133,"Chance",ha="right",va="bottom",color="#51565B",fontsize=8.4)
    p2.axhline(.86875,ls=":",color="#4A4A4A",lw=.9)
    p2.set(xlabel="Final task-dependent variance $H$",ylabel="Next-class Bayes accuracy",
           xlim=(-.06,1.02),ylim=(.08,.92))
    p2.yaxis.set_major_formatter(PercentFormatter(1.))
    p2.set_title(r"c   Noisy readout, $\sigma=0.4$",loc="left",fontweight="bold")
    p2.grid(alpha=.23,lw=.6)
    p3=ax[1,1]
    data=read_series(axis,["optimizer","seed"],"task_dependent")
    for (opt,seed), v in data.items():
        if opt=="GD":
            continue
        p3.plot(v[:,0],v[:,1],color="#313E6B" if seed!="7331" else "#A14528",
                alpha=.28 if seed!="7331" else .88,lw=1.25)
    p3.axhline(1,color="#373737",lw=1.1,ls="--")
    p3.text(2965,.988,"GD (8 seeds)",ha="right",va="top",fontsize=8.5,color="#373737")
    p3.text(2950,.756,"7 of 8 SGD runs",ha="right",va="bottom",fontsize=8.5,color="#313E6B")
    p3.set(xlabel="Parameter updates",ylabel="Task-dependent variance $H$",ylim=(.724,1.017),xlim=(0,3000))
    p3.set_title("d   Pure-task initialization: stochastic exit",loc="left",fontweight="bold")
    p3.grid(alpha=.23,lw=.6)
    hl=[Line2D([0],[0],color=COLORS[k],lw=2,label=v) for k,v in LABELS.items()]
    hl+=[Line2D([0],[0],color="#494949",lw=1.35,label="Full gradient",ls="-"),
         Line2D([0],[0],color="#494949",lw=1.35,label="64-pair SGD",ls="--")]
    fig.legend(handles=hl,loc="upper center",bbox_to_anchor=(.54,.963),ncol=3,frameon=False,fontsize=9)
    fig.text(.09,.025,"Synthetic finite refresh chain: four jointly whitened output dimensions, eight paired seeds per condition.",fontsize=8.7,color="#424850")
    for form in ("svg","png"):
        fig.savefig(root/f"dynamics_deep.{form}",dpi=230,facecolor="white",bbox_inches="tight")
    print("Wrote dynamics_deep.svg and dynamics_deep.png")


if __name__=="__main__":
    main()

