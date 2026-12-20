"""Publication panel from the one-step finite-support computation, no invented data."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

p=Path(__file__).parent
with (p/'one_step_results.csv').open() as fd:
    rr=list(csv.DictReader(fd))
a={k:np.array([float(r[k]) for r in rr]) for k in rr[0]}
plt.rcParams.update({'font.size':9,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'font.family':'DejaVu Sans'})
fig,(ax,bx)=plt.subplots(1,2,figsize=(9,3.55),gridspec_kw={'width_ratios':[1.35,1]})
x=a['batch']
ax.axhline(50,color='#8b8d94',lw=1,ls=':',zorder=1)
ax.plot(x,100*a['mean_exact_readout_Bayes'],marker='o',lw=2,ms=4,label='Exact code, no noise',color='#243044')
for s,col,mark in [('0.005','#a53f25','s'),('0.02','#1a756b','D'),('0.1','#4567a0','^')]:
    lo=100*a[f'gaussian_sigma_{s}_lower']; hi=100*a[f'gaussian_sigma_{s}_upper']
    ax.fill_between(x,lo,hi,color=col,alpha=.20,linewidth=0)
    ax.plot(x,lo,marker=mark,ms=3.6,lw=1.6,label=r'Gaussian readout, $\sigma=$'+s,color=col)
ax.set(ylabel='Mean next-class accuracy (%)',ylim=(47,102))
ax.legend(loc='upper center',bbox_to_anchor=(.50,-.225),ncol=2,fontsize=7.1,frameon=False,labelspacing=.40,columnspacing=1.0)
ax.set_title('Exact and noisy readout separate',loc='left',pad=9)
bx.plot(x,a['rms_task_coeff'],marker='o',color='#1a756b',ms=4,lw=2,label='Exact-support RMS')
bx.plot(x,.05/np.sqrt(x),ls='--',color='#9b6036',lw=1.25,label=r'$\eta/\sqrt{n}$ reference')
bx.set(yscale='log',ylabel=r'RMS task coefficient $w_B^+$',ylim=(.0024,.072))
bx.legend(loc='lower left',frameon=False,fontsize=7.4)
bx.set_title('Stochastic task amplitude shrinks',loc='left',pad=9)
for i,a0 in enumerate((ax,bx)):
    a0.set_xscale('log',base=2)
    a0.set_xticks(x,labels=[str(int(k)) for k in x])
    a0.set_xlabel(r'Independent pairs in the minibatch, $n$')
    a0.grid(axis='y',color='#e8e9eb',lw=.65)
    a0.annotate('AB'[i],(-.09,1.075),xycoords='axes fraction',weight='bold',color='#243044')
fig.text(.07,.03,r'One normalized alignment step from the population optimum; $\alpha=199/200$, $\beta=98/99$, $\eta=0.05$.',fontsize=8,color='#4c5462')
fig.subplots_adjust(left=.085,right=.99,top=.83,bottom=.33,wspace=.32)
for ext in ['svg','pdf','png']: fig.savefig(p/f'one_step_dynamics.{ext}',dpi=170)
