"""Confirm frozen results independently, test seed sensitivity and no-name control."""
import replay
from combined import *
from scipy.stats import binomtest


def holm(p):
    asc=np.argsort(p)
    raw=np.array(p)[asc]*np.arange(len(p),0,-1)
    return np.minimum(1,np.maximum.accumulate(raw))[np.argsort(asc)].tolist()


def verify(s,pred,ref):
    z=summary(s,pred)
    assert z['fixes']==ref['fixes'] and z['breaks']==ref['breaks']
    # Scalar geodesic scoring via the original implementation
    pts=[tuple(s.P[i,j]) if s.ok[i,j] else None for i,j in enumerate(pred)]
    hits=gate.hit_vectors(pts,[{'gt':gt} for gt in s.gt])
    assert np.array_equal(s.hit(pred),np.array([hits[t] for t in T]).T)


def compare(s,p,q):
    ret=summary(s,p,s.hit(q))
    delta=s.hit(p).astype(int)-s.hit(q)
    ret.update(uncertainty(delta,None))
    ret['holm']=holm(ret['p'])
    z,count=np.unique(delta.sum(axis=1),return_counts=True)
    draws=np.random.default_rng(SEED).multinomial(len(delta),count/s.n,size=20000)@z
    ret['macro_ci']=np.percentile(20*draws/s.n,[2.5,97.5]).tolist()
    return ret


data=json.load(gzip.open(sys.argv[1]))
s=Split(data['yfcc4k'],'yfcc4k')
dev=Split(data['im2gps3k'],'im2gps3k')
refs=json.load(open('yfcc4k_expanded.json'))['results']
full=variant(s,True)
off=variant(s,True,X)
verify(s,full,refs['Primary'])
verify(s,off,refs['X_off'])
y=dev.hit(variant(dev,True)).astype(int)-dev.hit(variant(dev,True,X))
orig=dev.names.copy(),s.names.copy()
out={}
for names in [True,False]:
    if not names:
        dev.names[:]=False
        s.names[:]=False
    for seed in range(SEED,SEED+10 if names else SEED+1):
        replay.SEED=seed
        value=fit_predict(dev,s,True,X,y,False).mean(1)
        mask=value>.001
        pred=np.where(mask,full,off)
        stats=summary(s,pred)
        stats['calls']=int(mask.sum())
        stats['holm']=holm(stats['p'])
        out[str(seed) if names else 'no_name']=stats
        if names and seed==SEED:
            verify(s,pred,refs['X_stop_0.001'])
            out['comparisons']={k:compare(s,pred,j) for k,j in
                                  [('V3',s.base),('full',full),('off',off),('mixed_anchor',s.original(s.med(C+Q)))]}
            # Compact per-photo decisions to replicate tests. Do not expose coordinates.
            with gzip.open('paired_hits.csv.gz','wt') as f:
                w=csv.writer(f)
                w.writerow(['row_hash','requested_32b','score','v3','full','off','routed'])
                for i in s.i:
                    codes=[''.join(map(str,s.H[i,j[i]].astype(int))) for j in (s.base,full,off,pred)]
                    w.writerow([s.ids[i],int(mask[i]),round(value[i],9),*codes])
out['scale_no_32b']=compare(s,off,s.base)
out['scale_vs_mixed']=compare(s,full,s.original(s.med(C+Q)))
for key in ('Q_N3','Q_N4','Q_Nadaptive','Q_Nrandom'):
    if key=='Q_N3':idx=scale(s,s.med(C+Q[:3]),rule='city',fine=500)
    elif key=='Q_N4':idx=scale(s,s.med(C+Q[:4]),rule='city',fine=500)
    else:
        signal=s.spread(s.med(Q[:3]),Q[:3]) if key=='Q_Nadaptive' else np.zeros(s.n)
        idx=np.where(mask_top(signal,.5,s.tie),full,scale(s,s.med(C+Q[:3]),rule='city',fine=500))
    verify(s,idx,refs[key])
    out[key]=compare(s,idx,full)
Path('robust.json').write_text(json.dumps(out,indent=2))
for k,v in out.items():
    if 'calls' in v: print(k,v['calls'],v['net'],round(v['macro'],4))
for k,v in out['comparisons'].items():print(k,v['net'],v['macro'],v['macro_ci'],v['holm'])
