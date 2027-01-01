"""One fixed geospatial correction on a purchased V47 terminal."""
from domain50 import *
from check import combine
from confirm import linear,project
from rare import opinions,fuse
from factor46 import F37,points37,lookup15,access37,visible,evidence,decide
from outcome46 import digest

def amend(ds,m,sl=1,dst=1):
    b=source(ds)[0];s=state(ds,m)
    if not (sl and dst):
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
        r=s.r
        r.p=points[b.i,t[used,b.i]]
        r.stop=old
        r.used=used
        s.old=decide(r)
        s.q[:,0]=s.old
        s.valid[:,0]=np.isfinite(s.old).all(1)
        s.d[:,0]=np.nan_to_num(geo(s.old[:,None],s.x),nan=1.e7)
        s.gap=geo(s.old[:,None],s.q)
    return s

def output(ds,m,sl=1,dst=1,calibration=False):
    s=amend(ds,m,sl,dst);x=context45(ds,s)
    j=choose(s,x,relation(ds,s,x),sl,dst)
    prior=s.q[s.r.i,j]
    if not (sl and dst):
        stop=amend(ds,m*0,sl,dst).old if m.any() else s.old
    else:stop=starting_point(ds)
    old=accept(s,prior,stop)[0]
    # Preserve the full candidate bank including the frozen V43 and V47 solutions.
    s.q=np.concatenate([old[:,None],s.q],1)
    s.valid=np.isfinite(s.q).all(2)
    s.d=np.concatenate([np.nan_to_num(geo(old[:,None],s.x),nan=1.e7)[:,None],s.d],1)
    relevant=distance(old)>100
    rows=s.r.i[relevant]
    k=np.zeros_like(s.r.i)
    if len(rows):
        sub=NS(**{a:(v[rows] if isinstance(v,np.ndarray) else v) for a,v in vars(s).items()})
        ev=combine(relation(ds,sub,NS(words=x.words[rows])),sl,dst).diff
        strength=sum(((sub.d[:,:,part]<=radius)&(sub.weights[:,None,part]>0)).any(2).astype(float)
                     for radius in (25,200) for part in sub.fam)*.5
        score=ev@np.array([.05,.20,.40,.25,.10])+.05*strength
        ok=sub.valid&(geo(old[rows,None],sub.q)>25)&(distance(sub.q)<=25)&(strength>0)
        # Exclude original V43 from the alternative set if V47 has already replaced it.
        ok[:,1]=False
        k[rows]=np.where(ok,score,-1e8).argmax(1)
    q=s.q[s.r.i,k]
    if not calibration:return q,old
    # Compute confidence only at the two selected positions.
    s.d=s.d[s.r.i[:,None],np.stack([k*0,k],1)]
    op=opinions(s)
    if dst:y=fuse(op,sl,dst)
    elif sl:y=linear(op)
    else:
        n=sum((w>0).astype(float) for q0,w in op).clip(1)
        y=NS(pro=sum(q0 for q0,w in op)/n,ignorance=0.)
    prob=project(ds,y)
    assert np.isfinite(prob).all() and (np.diff(prob,axis=2)>=0).all()
    return q,old,prob

def table50(ds):
    # Scoring only. Policy is never passed any of these arrays.
    b=source(ds)[0];t,_,upper=evaluation(ds)
    folder=Path(__file__).parent/'evaluation_cache';folder.mkdir(exist_ok=True)
    hh=hashlib.sha256(digest().encode())
    for fname in [__file__,'domain50.py','../calibration47/supported47.py']:
        hh.update((Path(__file__).parent/fname).read_bytes())
    file=folder/(ds+'_'+hh.hexdigest()[:10]+'.npz')
    if not file.exists():
        values=[]
        for a in range(4):
            q,old,prob=output(ds,np.full(len(b.i),a),calibration=True)
            np.testing.assert_array_equal(t[a],hits(ds,old))
            h=hits(ds,q)
            assert np.all(h<=upper[a])
            values.append((h,prob,geo(q,old)>0))
        h,p,c=map(np.stack,zip(*values))
        tmp=file.with_suffix(f'.{os.getpid()}.npz')
        np.savez_compressed(tmp,hit=h,prob=p,change=c,tie=b.tie)
        tmp.replace(file)
    with np.load(file) as z:
        np.testing.assert_array_equal(b.tie,z['tie'])
        return z['hit'],z['prob'],z['change']
if __name__=='__main__':
    for ds in sys.argv[1:] or ['disjoint','im2gps3k','yfcc4k','complete']:
        t,p,c=table50(ds);b=source(ds)[0]
        m=solve(ds,plan(ds));h=t[m,b.i]
        print(ds,'changes',sum(c[m,b.i]),'net',(h-evaluation(ds)[0][m,b.i]).sum(0),flush=True)
