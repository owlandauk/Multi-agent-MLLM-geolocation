"""Sensitivity to relative ordering of equal priority observations. V ties only."""
from locked40 import *
def ties40(ds):
    src=cohort7(ds)
    b=scoring37(ds)
    with np.load(F40/ds/'arms.npz') as z:
        assert str(z['model'])==ver40()
        t=z['t111']
        rng=np.random.default_rng(2026123040)
        qkeys=[z['q'+key] for key in ['111','110','simple','previous']]
        n=z['n111']
        def cutoff(q):
            a=np.partition(q,len(q)-b.vlim)[len(q)-b.vlim]
            return ((q==a).sum(),b.vlim-(q>a).sum())
        def hit(q,tie):
            v=take(q,b.i>=0,tie,b.vlim)
            r=take(n[b.i,v.astype(int)],b.i>=0,b.tie,b.nlim)
            k=t[2*v+r,b.i]
            return b.hit[b.i,k].sum(0)
        original=np.stack([hit(q,b.tie) for q in qkeys])
        table=[]
        for _ in range(200):
            tie=rng.permutation(b.tie)
            table.append(np.stack([hit(q,tie) for q in qkeys]))
        z=np.stack(table)
        a=(z[:,:1]-z[:,1:]).sum(2)
        print(ds,[tuple(map(int,cutoff(q))) for q in qkeys],(original[:1]-original[1:]).sum(1),a.mean(0),np.round((a>0).mean(0),2),flush=True)
if __name__=='__main__':
    for ds in ALL[2:]:ties40(ds)
