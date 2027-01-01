"""Full 2^3 online ablation of V53 with fixed priors, V pilot design and query caps."""
from validate53 import *
from factor46 import product
from time import monotonic

def policies53(ds,seed,sl,dst):
    w=inputs48(ds,seed,sl,dst);c=adapted53(ds,seed,'missing',sl,dst)
    r=allocate(ds,mix53(w,c,'pessimistic'))
    for m in r.values():
        assert budget(m)==quotas(ds,K) and (m[w.pilot]>=2).all()
    return r['myopic'],r['plan']

def outputs53(ds,sl,dst,m):
    b=source(ds)[0]
    if sl and dst:
        t,pr,_=table50(ds)
        return t[m,b.i],pr[m,b.i,1]
    q,_,posterior=output(ds,m,sl,dst,True)
    p=posterior[:,1]
    assert np.isfinite(p).all() and p.min()>=-1.e-8 and p.max()<=1.+1.e-8
    return hits(ds,q),p

def cache53(ds,sl,dst,mixed):
    # This bank belongs to the evaluator alone. Build each arm from its own paid branch.
    b=source(ds)[0]
    if sl and dst:
        t,pr,_=table50(ds);return t,pr[:,:,1]
    rows=[outputs53(ds,sl,dst,np.full(len(b.i),j)) for j in range(4)]
    t,p=map(np.stack,zip(*rows))
    h,pr=outputs53(ds,sl,dst,mixed)
    np.testing.assert_array_equal(t[mixed,b.i],h)
    np.testing.assert_allclose(p[mixed,b.i],pr,atol=1.e-8)
    return t,p

def check(ds,seeds=range(1700,1748)):
    b=source(ds)[0];start=monotonic();arms={}
    for sl,dst in product([1,0],repeat=2):
        paths=np.array([policies53(ds,s,sl,dst) for s in seeds])
        if sl and dst:np.testing.assert_array_equal(paths[0,1],masks53(ds,seeds[0])[0]['plan'])
        t,p=cache53(ds,sl,dst,paths[0,1])
        for depth in (0,1):
            m=paths[:,depth]
            h=t[m,b.i];err=(p[m,b.i]-h)**2
            arms[f'{sl}{dst}{depth}']=(h,err.mean(1))
        print(ds,sl,dst,'seeds',len(seeds),'seconds',round(monotonic()-start,1),flush=True)
    for j,f in enumerate(['SL','DST','Bellman']):
        pairs=[(k,k[:j]+'0'+k[j+1:]) for k in arms if k[j]=='1']
        dif=np.stack([arms[a][0]-arms[d][0] for a,d in pairs])
        cal=np.stack([arms[a][1]-arms[d][1] for a,d in pairs])
        for tag,z,e in [('factor',dif,cal),('full',dif[[pairs.index(('111','111'[:j]+'0'+'111'[j+1:]))]],cal[[pairs.index(('111','111'[:j]+'0'+'111'[j+1:]))]])]:
            avg=z.mean((0,1))
            ci=bootstrap({'plan':avg,'r':0*avg},b.group,['r'],reps=8000)[:,0] if avg.any() else np.zeros((1,5))
            print(ds,f,tag,'net',avg.sum(0).round(2),'200 fix/break',np.round([(z[...,2]==v).sum(-1).mean() for v in (1,-1)],2),
                  'brier',round(e.mean(),6),'200',round(e[...,2].mean(),6),'wins',sum(z.mean(0).sum((1,2))>0),
                  'CI',np.percentile(ci.sum(1),[2.5,97.5]).round(1),'CI200',np.percentile(ci[:,2],[2.5,97.5]).round(1),flush=True)
if __name__=='__main__':
    assert sha(ARCHIVE.read_bytes())==LOCK
    for ds in sys.argv[1:] or ('disjoint','im2gps3k','yfcc4k','complete'):check(ds)
