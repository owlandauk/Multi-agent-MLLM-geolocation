"""Reallocate address budget using the chance of an unresolved first reply.
This tests whether purchasing an address for unresolved names can rescue
two-stage planning when a stand-alone address is usually preferred.
"""
from strata52 import *

def option52(ds,w,typ,k=K):
    # A regional dispute can affect 200,750,2500 km. Model one discounted
    # scale hit with probability 1/10. Consensus across both anchors
    # indicates no additional opportunity. Do not penalize a resolved vote.
    bonus={'ambiguous':[0,0,0,0,.5,.5,1,0],
           'discovery':[0,0,0,1,0,0,0,0],
           'arbitrate':[0,1,1,0,0,0,0,0]}[typ]
    v,l=update52(ds,w,'local')
    p=estimate(ds,w.pilot,'lower')
    g=max(2*p-1,0)**2
    v0=w.tables.one[:,1];l0=w.tables.later[1]
    v=v0+g*(v-v0)
    # Discount the value of an address by the estimated probability of
    # obtaining an informative response. N and V caps remain unchanged.
    l=l0+g*(l-l0)+.02*p*np.array(bonus)
    return policy52(ds,w,v,l,k)

def scan(ds):
    b=source(ds)[0];t=table50(ds)[0];out={}
    for seed in range(1200,1206):
        w=inputs48(ds,seed);old=route(ds,w,K)['plan']
        for tag in ['ambiguous','discovery','arbitrate']:
            m=option52(ds,w,tag)
            h=t[m['plan'],b.i]
            out.setdefault(tag,[]).append(np.r_[sum(m['plan']==3),(h-t[old,b.i]).sum(0),
                 [(h-t[m[x],b.i]).sum() for x in ('myopic','adv','static','fixed')]])
    for tag,a in out.items():print(ds,tag,np.mean(a,0).round(1),flush=True)
if __name__=='__main__':
    for ds in sets:scan(ds)
