"""Small geodesic corrections across 750 and 2500 km boundaries."""
from pilot43 import *
def refine(r,p,rad=2500,limit=150,buffer=50):
    x=np.concatenate([r.x,r.lex,r.city],1)
    before=geo(p[:,None],x)
    i,j=np.where((before>rad)&(before<=rad+limit))
    g=before[i,j]
    q=toward(p[i],x[i,j],np.minimum(limit,g-rad+buffer)/g)
    after=geo(q[:,None],x[i])
    delta=np.stack([(after<=h).astype(int)-(before[i]<=h) for h in RADII],1)
    change=delta.sum(2)
    eligible=(change[:,2:]>=0).all(1)&(change[:,3:].sum(1)>0)
    scores=change[:,3:].sum(1)+.5*change[:,2]+.25*change[:,1]
    scores-=.1*(g-rad)/limit
    for kind,ok in [('net',eligible),('safe',eligible&(delta[:,2:]>=0).all((1,2))),('fine',eligible&(change[:,1]>=0))]:
        best=np.zeros(len(r.i))
        np.maximum.at(best,i[ok],scores[ok])
        take=ok&(best[i]==scores)
        out=p.copy()
        out[i[take]]=q[take]
        yield kind,out

def scan(ds):
    r=original(ds);p=terminal(r);old=hits(ds,p)
    rows={};guards=protect(r)
    for rad in [750,2500]:
        for limit in [25,100,200]:
            for kind,q in refine(r,p,rad,limit):
                delta=hits(ds,q)-old
                for tag in ['isolated','none','outlier','low','bare','nov']:
                    rows[rad,limit,kind,tag]=delta[guards[tag]].sum(0)
    return rows

if __name__=='__main__':
    data=[scan(ds) for ds in sets]
    allz={k:np.stack([r[k] for r in data]) for k in data[0]}
    for k,z in sorted(allz.items(),key=lambda x:x[1][:3].sum(),reverse=True):
        if z[:3].sum(1).min()>=-3 and z[3].sum()>=2:print(k,'net',z.sum(1),'fine',z[:,:2].sum(1),'2500',z[:,4],'dis',z[3])
    print('max',max(z[3].sum() for z in allz.values()))
