"""Decompose adaptive routing swaps against precommitted V, for diagnosis only."""
from validate52 import *
def swaps(ds,seed):
    b=source(ds)[0];w=inputs48(ds,seed)
    r=allocate(ds,w)
    a,c=r['plan'],r['fixed']
    assert np.array_equal(a%2,c%2)
    n=(a%2)>0
    z=event_n(b,n)
    t=table50(ds)[0]
    h=t[a,b.i]-t[c,b.i]
    print(ds,'net',h.sum(0),flush=True)
    for k in range(-1,7):
        pair=[]
        for sel in [(a>c)&(z==k),(c>a)&(z==k)]:
            pair.append([int(sel.sum()),*h[sel].sum(0).tolist()])
        if any(s[0] for s in pair):print(k,*pair)
if __name__=='__main__':
    for ds in sets:swaps(ds,1600)
