"""Protect point estimates backed by precise evidence or distinctive locations."""
from modes43 import *

def masks(r):
    d=geo(r.x,r.p[:,None]);g=d[:,6]
    v=r.s.spec[:,7]&(d[:,7]<25)
    name=(g<=25)&r.s.spec[:,6]
    lex=geo(r.lex[:,:6],r.p[:,None])
    strong=(lex<1).any(1)
    near=(d[:,:6]<25).sum(1)
    return dict(base=~v,nostreet=~(v|r.s.street),nog=~name,nocity=~strong,rare=near==0,
                nometro=~name&~strong,loose=g>25,off=g>200)
def scan(ds):
    r=original(ds);old=hits(ds,r.p)
    rows={};guards=masks(r);z=modes(r,True)
    for penalty in [1.,2.]:
        q=pick(r,z,penalty=penalty)
        gap=geo(r.p,q)
        for retreat in [0.,15.,35.]:
            # Move closer to the original while still covering the alternative.
            step=np.maximum(gap-retreat,2*gap-195)
            pt=toward(r.p,q,np.minimum(1,step/gap.clip(.1)))
            delta=hits(ds,pt)-old
            for tag,gate in guards.items():
                rows[tag,retreat,penalty]=delta[gate].sum(0)
    return rows

if __name__=='__main__':
    data=[scan(ds) for ds in sets]
    allz={k:np.stack([r[k] for r in data]) for k in data[0]}
    for k,z in allz.items():
        if z[3,2]>=5 or z[:,2].min()>=1 and z[:3,:2].sum()>=-4:print(k,'net',z.sum(1),'fine',z[:,:2].sum(1),'200',z[:,2],'dis',z[3])
