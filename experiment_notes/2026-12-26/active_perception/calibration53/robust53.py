"""Model uncertainty for conditional V. Hold stand-alone N fixed under channel drift."""
from prior53 import *

def mix53(w,c,kind):
    # The channel may disappear or get more reliable. It cannot change
    # what the name-only query would have returned in the absence of V.
    v0=w.tables.one[:,1];v1=c.tables.one[:,1]
    l0=w.tables.later[1];l1=c.tables.later[1]
    if kind=='invariant':v,l=v1,l1
    elif kind=='pessimistic':v,l=np.minimum(v0,v1),np.minimum(l0,l1)
    elif kind=='innovation':v,l=v0,v0[:,None]+(l1-v1[:,None])
    elif kind=='centered':
        delta=l1-l0
        v,l=v0,l0+delta-(delta*w.p[1]).sum(1,keepdims=True)
    elif kind=='safe':
        # Trust a conditional opportunity premium only when both models concur.
        v=v0
        d0=l0-v0[:,None];d1=l1-v1[:,None]
        l=v[:,None]+np.where(d0*d1>0,np.sign(d0)*np.minimum(abs(d0),abs(d1)),0.)
    else:raise KeyError(kind)
    return NS(**(vars(w)|dict(tables=NS(one=np.column_stack([w.tables.one[:,0],v]),later={1:l}))),)

def screen53(ds):
    b=source(ds)[0];t=table50(ds)[0];out={}
    for seed in range(1200,1206):
        w=inputs48(ds,seed);old=allocate(ds,w)['plan']
        c=adapted53(ds,seed,'missing')
        for tag in ['invariant','pessimistic','innovation','centered','safe']:
            m=allocate(ds,mix53(w,c,tag))
            h=t[m['plan'],b.i]
            out.setdefault(tag,[]).append(np.r_[sum(old!=m['plan']),(h-t[old,b.i]).sum(0),
                 [(h-t[m[x],b.i]).sum() for x in ('myopic','adv','static','fixed')]])
    for tag,a in out.items():print(ds,tag,np.mean(a,0).round(1).tolist(),flush=True)
if __name__=='__main__':
    for ds in ('im2gps3k','yfcc4k','disjoint','complete'):screen53(ds)
