"""Common-mode ambiguity can make an additional textual query less informative."""
from signals49 import *
def robust_gain(ds,w,kind='both'):
    sig=forecast49(ds)
    # Discount the upside when the option depends on locating a city that the
    # original five coordinate samples cannot localize consistently. Losses stay.
    risk=np.sqrt(sig['revision']*sig['alternative'])
    safety=1-risk
    first={};later={};one=w.tables.one.copy()
    def discount(v):
        return np.minimum(v,0.)+safety[:,None]*np.maximum(v,0.)
    for a in (1,2):
        first[a]=discount(w.first[a]) if kind in ('both','first') else w.first[a]
        later[a]=discount(w.tables.later[a]) if kind in ('both','later') else w.tables.later[a]
        one[:,a-1]=lower(first[a],w.p[a],.1)
    two=np.column_stack([lower(first[a]+np.maximum(later[a],0),w.p[a],.1) for a in (1,2)])-np.maximum(one[:,::-1],0)
    return NS(**(vars(w)|dict(first=first,tables=NS(one=one,two=two,later=later))))

def check(ds):
    b=source(ds)[0];w=inputs48(ds);m=solve(ds,w)
    arms={method:solve(ds,robust_gain(ds,w,method)) for method in ['both','first','later']}
    t=evaluation(ds)[0];h=t[m,b.i]
    for k,q in arms.items():
        d=t[q,b.i]-h
        print(ds,k,'swaps',sum(m!=q),'delta',d.sum(0),'sum',d.sum(),flush=True)
if __name__=='__main__':
    for ds in sets:check(ds)
