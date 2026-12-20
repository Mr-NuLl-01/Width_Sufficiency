"""Exact-support deterministic quadrature, not a neural-network training run."""
import csv
from math import erf, sqrt, fsum
from pathlib import Path

alpha, beta = 199/200, 98/99
eta = 0.05
sigmas = (0.005, 0.02, 0.1)
batch_sizes = (1, 4, 16, 64, 128, 256)

def Phi(x):
    return 0.5*(1+erf(x/sqrt(2)))

def dist(batch):
    p = (1+alpha*beta)/4
    q = 1-2*p
    mass=[1.]
    for _ in range(batch):
        dst=[0.]*(len(mass)+2)
        for i,r in enumerate(mass):
            dst[i]+=p*r
            dst[i+1]+=q*r
            dst[i+2]+=p*r
        mass=dst
    assert abs(fsum(mass)-1)<2e-12
    calc=fsum(r*((i-batch)/batch)**2 for i,r in enumerate(mass))
    assert abs(calc-2*p/batch)<2e-12
    return mass

records=[]
for b in batch_sizes:
    p=dist(b)
    ab=[(1/sqrt(1+(eta*k/b)**2),eta*k/b/sqrt(1+(eta*k/b)**2)) for k in range(-b,b+1)]
    avg=lambda f:fsum(mass*f(a,t) for mass,(a,t) in zip(p,ab))
    r={'batch':b,'eta':eta,'prob_exactly_zero_task_coefficient':p[b],
       'rms_task_coeff':sqrt(avg(lambda a,t:t*t)),
       'mean_lag_alignment_decrease':(alpha-beta)*avg(lambda a,t:t*t),
       'mean_exact_readout_Bayes':0.5+(beta/2)*(1-p[b])}
    for s in sigmas:
        # Oracle is given A. A decoder WITHOUT A first uses sign(z), then subtracts
        # a*sign(z). On correct A it agrees with the oracle. Uniform tail bound:
        gain=avg(lambda a,t:beta*(Phi(abs(t)/s)-.5))
        minus=avg(lambda a,t:Phi(-(a-abs(t))/s))
        lo=max(.5,.5+gain-minus)
        hi=.5+gain
        assert lo<=hi+2e-14
        r[f'gaussian_sigma_{s}_lower']=lo
        r[f'gaussian_sigma_{s}_upper']=hi
    records.append(r)
out=Path(__file__).with_name('one_step_results.csv')
with out.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(records[0]))
    w.writeheader()
    w.writerows(records)
for r in records: print(r)
