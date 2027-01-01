"""Cross online SL, DST and planning depth. Hold pilot, history and costs fixed."""
from v46 import *
from outcome46 import outcome, state, context45, relation, choose, fuse, opinions, F37
from confirm import linear, project
from rare import metrics
from final43 import decide, evidence, geo
from v37_data import lookup15,access37,visible,points37
from itertools import product

def purchases(ds,seed,sl,dst):
    b,pos=source(ds)
    paid=sample(ds,seed,mode='all')
    rate=estimate(ds,paid,'lower')
    c=initial_model(ds,paid,rate,sl,dst)
    w=policy(ds,c,scale=.05*max(2*rate-1,0)**2,direction=1,center=True)
    for depth in (1,2):
        m,o=replay(b,pos,w,PRICES,CAP[ds],depth=depth,chunk=256)
        assert np.all(m[paid]>=2) and budget(m)==CAP[ds] and np.all((o&m)==o)
        yield depth-1,m

def decode(ds,m,sl,dst):
    b=source(ds)[0]
    off=np.zeros_like(b.i,bool)
    points=points37(b,lookup15(ds,b),access37(ds,b,visible(b,off,off)).places)
    with np.load(F37/ds/'arms.npz') as z:t=z[f't{sl}{dst}1']
    idx=t[m,b.i]
    assert not np.any((idx==8)|((idx==7)&(m<2))|((idx>=9)&(idx<14)&(m%2==0)))
    old=points[b.i,t[0]]
    new=points[b.i,idx]
    shift=geo(old,new)
    change=evidence(b,m,old,new).mean(1)
    used=np.where((shift>25)&(shift<=2500)&(change<-.25),0,m)
    s=state(ds,m)
    r=s.r
    r.p=points[b.i,t[used,b.i]]
    r.stop=old
    r.used=used
    pred=decide(r)
    if sl and dst:np.testing.assert_allclose(s.old,pred)
    s.q[:,0]=s.old=pred
    s.valid[:,0]=np.isfinite(pred).all(1)
    s.d[:,0]=np.nan_to_num(geo(pred[:,None],s.x),nan=1.e7)
    s.gap=geo(pred[:,None],s.q)
    x=context45(ds,s)
    k=choose(s,x,relation(ds,s,x),sl,dst)
    sub=opinions(s)
    if dst:y=fuse(sub,sl,dst)
    elif sl:y=linear(sub)
    else:
        n=sum((w>0).astype(float) for q,w in sub).clip(1)
        y=NS(pro=sum(q for q,w in sub)/n,ignorance=0.)
    prob=project(ds,y)[b.i,k]
    assert np.isfinite(prob).all() and prob.min()>=-1e-8 and prob.max()<=1+1e-8
    return s.q[b.i,k],prob

def assessment(ds,seed=None):
    b=source(ds)[0]
    data={}
    for sl,dst in product(range(2),repeat=2):
        for p,m in purchases(ds,seed,sl,dst):
            key=f'{sl}{dst}{p}'
            data[key]=(*decode(ds,m,sl,dst),m)
    # Evaluation starts here. The terminal reliability score is a diagnostic.
    h={k:hits(ds,x[0]) for k,x in data.items()}
    tab=outcome(ds)
    for k in ('110','111'):np.testing.assert_array_equal(h[k],tab['11'][data[k][2],b.i])
    np.testing.assert_array_equal(data['111'][2],solve(ds,plan(ds,seed)))
    score={k:np.array(metrics(x[1],h[k])) for k,x in data.items()}
    print(ds,'cap',CAP[ds], 'cost',round(cost(data['111'][2]),3),'arm totals', {k:int(h[k].sum()) for k in h},flush=True)
    for j,f in enumerate(['SL','DST','plan']):
        pairs=[(k,k[:j]+'0'+k[j+1:]) for k in h if k[j]=='1']
        dif=np.stack([h[a]-h[d] for a,d in pairs])
        cal=np.stack([score[a]-score[d] for a,d in pairs])
        print(f,'total',dif.sum((1,2)),'mean net',dif.sum(1).mean(0),'200 fix/break',[(dif[:,:,2]==t).sum(1).mean() for t in (1,-1)],
              'mean delta brier/ece',cal.mean((0,2)).round(6),'200',cal[:,:,2].mean(0).round(6),flush=True)
if __name__=='__main__':
    for ds in sys.argv[1:] or ['disjoint','im2gps3k','yfcc4k','complete']:assessment(ds)
