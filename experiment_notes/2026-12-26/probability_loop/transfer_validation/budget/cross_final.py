"""Candidate branch. Only distances between already observed proposals enter the score."""
import numpy as np
from stopping import voi

def information(d,ag,city,gdist,prior,mode='cross'):
    # Binary correctness in each nested region, with a discounted 7B vote.
    # A null observation cannot change the optimal stopping decision.
    b,q=d[:,:3],d[:,3:]
    nb,nq=(b<1e5).sum(1),(q<1e5).sum(1)
    gap=(q<=2500).sum(1)-(gdist[:,3:]<=2500).sum(1)
    if mode=='blind':gap=np.zeros_like(gap)
    if mode=='swap':gap=(b<=2500).sum(1)-(gdist[:,:3]<=2500).sum(1)
    erasure=(ag>2500)*np.maximum(0,gap)/(nq+1)
    if mode in ('pivot','neutral'):
        gap750=(q<=750).sum(1)-(gdist[:,3:]<=750).sum(1)
        erasure=(ag>1500)*.5*(np.maximum(0,gap)+np.maximum(0,gap750))/(nq+1)
    info=0.
    for r,w in ((200,1.),(750,.5),(2500,.5)):
        pq=((q<=r).sum(1)+1)/(nq+2)
        pb=((b<=r).sum(1)+1)/(nb+2)
        # 1/2 for each family. Share Qwen2.5 mass between coordinates and G.
        p=.5*pq+.25*pb+.25*(ag<=r)
        gain=.5*(voi(p,.8)+voi(.5,.8))
        if mode in ('flat','neutral'):gain=voi(.5,.8)
        info+=w*gain*(ag>r)
    tight=(d.max(1)<=25)&city&(ag<=25)
    return info*(1-erasure)*np.where(city,1.,.5)+tight*.3+.01*(prior-4*city)

def protect(sa,sk,ak,ns,nk,na,ma,kind='both'):
    # Return masks selecting the pre-verifier output and direct medoid, respectively.
    keep=(sk>2500)&(ns>nk)
    if kind=='old':keep=np.zeros_like(keep)
    anchor=(((na>=2)&(ma>=2))&np.where(keep,(sa>1500)&(na>ns),(ak>1500)&(na>nk)))
    if kind!='both':anchor=np.zeros_like(anchor)
    return keep,anchor
