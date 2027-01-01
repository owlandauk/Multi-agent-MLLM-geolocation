"""Re-estimate novel-location mass using paid X only. Replan remaining purchases."""
from online import *

def route(b,method='bellman',mode='sequential',get_ids=False):
    pilot=upfront(b)
    p=calibrate_v(b,pilot,grouped=False)
    strong=method=='strong'
    post=not strong
    r=model(b,p,post=post)
    vkey=b.vscore if strong else 100*pilot+(r.myopic if method=='one' else r.q)
    v=pick(b,vkey,np.ones(len(b.i),bool),int(b.vquota)).astype(int)
    assert v[pilot].all()
    el=b.eligible[b.i,v]
    pool=pick(b,b.prior[b.i,v],el,min(el.sum(),int(b.xquota)))
    # Marginalize an unpurchased V before the terminal maximum.
    joint=np.where(v[:,None],b.stats[b.i,b.z,35:39],expect(p,b.stats[:,:,27:31]))
    pr=np.where(v[:,None],b.stats[b.i,b.z,31:35],expect(p,b.stats[:,:,23:27]))
    assert np.allclose(pr.sum(1),1)
    if post:joint[:,1:]=joint[:,1:].clip(0)
    y0=pr[:,1:].sum(1)
    delta=joint[:,1:].sum(1)/y0.clip(1e-10)-joint[:,0]/(1-y0).clip(1e-10)
    score=b.ranks[b.i,v,0] if strong else r.x[b.i,v]
    # The strong comparison already assigns a value to existing sites.
    # Only the change in predicted utility from recalibration is tested there.
    if strong:delta=delta/5
    x=np.zeros(len(v),bool)
    strata=bins(b,v)
    flat=np.where(v,b.avg[11],b.avg[5])
    for step in range(5):
        if mode=='fixed' or step==0:
            adj=score
        else:
            labels=b.actual[x,6*v[x]+5]
            pred=np.stack([predict(labels,strata,t,x) for t in (flat,y0)])
            mass=pred.mean((0,2))
            adj=score+delta*(mass-y0)
        ask=round((step+1)*b.limit/5)-x.sum()
        x|=pick(b,adj,pool&~x,ask)
    assert x.sum()==b.limit and v.sum()==b.vquota
    a=2*v+x
    if get_ids:return a
    return (outcomes(b,r)[a,b.i]-b.med).sum(0)

def run(name):
    rows=[]
    for c in COMB:
        b=read(name,c)
        rows.append(np.stack([route(b,k,mode) for k in ['strong','bellman','one'] for mode in ['fixed','sequential']]))
    data=np.stack(rows)
    print(name,'vs fixed by method',((data[:,1::2]-data[:,::2]).mean(0)).round(2))
    print('vs dv, vs one',((data[:,3:4]-data[:,[0,5]]).mean(0)*100/len(b.i)).round(3))
    print('mean pp',((data-data[:,:1]).mean((0,2))*100/len(b.i)).round(4))

if __name__=='__main__':
    for name in sys.argv[1:] or COHORTS:run(name)
