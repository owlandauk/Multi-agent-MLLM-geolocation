"""Fix a first action and solve the dual of the two-period quota problem."""
from recourse48 import *
def ordered(ds,w,action=1,mode='plan',cap=None):
    b,p=source(ds); i=b.i
    cap=cap or CAP[ds];remaining=np.array(cap)-[0,w.pilot.sum()]
    # Pilot V replies are committed and available before both stages.
    z=symbols(b,p,2,w.pilot,w.events)
    score=w.tables.one.copy()
    score[w.pilot,0]=w.tables.later[2][i[w.pilot],z[w.pilot]]
    a=action;other=3-a
    n1,n2=remaining[a-1],remaining[other-1]
    direct=score[:,a-1];outside=score[:,other-1]
    first_ok=(~w.pilot)|(a==1)
    last_ok=(~w.pilot)|(other==1)
    later=w.tables.later[a]
    first=w.first[a];prob=w.p[a]
    conditional=~w.pilot
    base=lower(first,prob,.1)
    def select(price):
        # Lagrangian in the second quota only. The first quota is exact for every price.
        follow=np.maximum(later-price,0)
        displaced=np.where(last_ok,np.maximum(outside-price,0.),0.)
        gain=lower(first+follow,prob,.1)-base
        if mode=='myopic':gain=displaced
        if mode=='exclusive':gain=0.
        if mode=='commit':gain=np.maximum(lower(first+later,prob,.1)-base-price,0.)
        rank=direct+np.where(conditional,gain-displaced,0.)
        choose=take(rank,first_ok,b.tie,n1).astype(bool)
        # Expected number of second-stage actions under the nominal response law.
        demand=((outside>price)&last_ok&~choose).sum()+((prob*(later>price)).sum(1)*choose*conditional).sum()
        return choose,demand
    if mode=='myopic':buy_first,_=select(0.)
    else:
        left=min(later.min(),outside.min());right=max(later.max(),outside.max())
        for _ in range(14):
            price=(left+right)/2
            buy_first,demand=select(price)
            if demand>n2:left=price
            else:right=price
    m=2*w.pilot+a*buy_first
    # Second-stage recourse consumes actual replies on purchased rows only.
    reveal=buy_first&conditional
    z=symbols(b,p,a,reveal,w.events)
    rank=outside.copy()
    rank[reveal]=later[i[reveal],z[reveal]]
    last=take(rank,last_ok,b.tie,n2).astype(bool)
    m+=other*last
    assert np.all(m[w.pilot]>=2) and budget(m)==cap
    return m

def screen(ds):
    b,p=source(ds)
    w=inputs48(ds)
    masks={str(a)+mode:ordered(ds,w,a,mode) for a in (1,2) for mode in ('plan','myopic','exclusive','commit')}
    base=solve(ds,w)
    h=evaluation(ds)[0]
    for k,m in masks.items():
        d=h[m,b.i]-h[base,b.i]
        print(ds,k,'diff',sum(m!=base),'both',sum(m==3),'net',d.sum(0),d.sum(),flush=True)
if __name__=='__main__':
    for ds in sets:screen(ds)
