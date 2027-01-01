"""Additional replay, after the main sweeps. Route extra Qwen3 draws without X or N features."""
import copy
from combined import *
from supplement import paired, candidate


def before(s,seen):
    # Explicit allowlist. No name probe, N geocodes, future Q samples or 32B.
    cols=C+seen
    center=s.med(cols)
    out=[s.city[:,G],s.street[:,V],s.city[:,V]]
    pts=[s.A,center,B,G,V]+seen
    for j in pts:
        out.append(s.valid(j))
        for r in (25,200,750,2500):
            out.append(s.supports(j,cols,r))
        out.append(np.log1p(s.spread(j,cols)))
    for j,k in itertools.combinations(pts,2):
        out.append(np.log1p(np.minimum(s.d(j,k),30000)))
    return np.array(out,dtype=np.float32).T.copy()


def need_n(s,a):
    # If G is missing with valid A, no consensus. With neither, retain fallback M.
    return np.where(s.valid(a),s.valid(G)&(s.d(a,G)>1250-1e-6),~s.valid(G))


def cheap(s,a):
    skip=~need_n(s,a)
    full=scale(s,a,x=False,rule='city',fine=500)
    # Simulate unavailable N by clearing all derived signals as well.
    m=copy.copy(s)
    m.M=s.M.copy()
    m.M[skip]=N[0]
    m.support=s.support.copy()
    m.support[skip]=0
    m.mcity=s.mcity.copy()
    m.mcity[skip]=False
    assert np.array_equal(scale(m,a,x=False,rule='city',fine=500),full)
    return full


def suite(s,seen,extra):
    a=s.med(C+seen)
    b=s.med(C+seen+extra)
    lo,hi=cheap(s,a),cheap(s,b)
    return a,b,lo,hi,s.hit(hi).astype(int)-s.hit(lo)


def route(dev,s,seen,extra,oof):
    a,b,lo,hi,y=suite(s,seen,extra)
    x=before(dev,seen)
    z=before(s,seen)
    # Perturb every withheld column. The request scores must be identical.
    m=copy.copy(s)
    h=[X]+N+extra
    m.D=s.D.copy()
    m.D[:,h,:]=m.D[:,:,h]=1e6
    m.P=s.P.copy()
    m.P[:,h]=np.nan
    m.ok=s.ok.copy()
    m.ok[:,h]=False
    m.names=~s.names
    assert np.array_equal(z,before(m,seen))
    del m
    target=y if oof else suite(dev,seen,extra)[-1]
    value=np.full(s.n,np.nan)
    for fold in (range(5) if oof else [-1]):
        train=dev.fold!=fold
        test=s.fold==fold if oof else np.ones(s.n,bool)
        if oof:assert not set(dev.group[train])&set(s.group[test])
        model=ExtraTreesRegressor(n_estimators=96,min_samples_leaf=24,max_features=.65,n_jobs=2,random_state=SEED)
        model.fit(x[train],target[train])
        value[test]=model.predict(z[test]).mean(1)
    assert np.isfinite(value).all()
    result={}
    def add(k,mask):
        p=np.where(mask,hi,lo)
        r=summary(s,p)
        r.update(calls=int(mask.sum()),rate=float(mask.mean()),samples=len(seen)+len(extra)*mask.mean(),
                 n_geo=int(need_n(s,np.where(mask,b,a)).sum()),
                 random_pp=float(((mask-mask.mean())[:,None]*y).mean()*100),
                 random_p=random_test(y,mask))
        if k in ('net50','stop','all','off'):
            r.update(uncertainty(s.hit(p).astype(int)-s.h0,s.group if oof else None))
            r['vs_all']=paired(s,p,hi)
        result[k]=r
    add('off',np.zeros(s.n,bool))
    add('all',np.ones(s.n,bool))
    add('stop',value>0.001)
    for tag,signal in [('net',value),('spread',s.spread(a,C+seen)),('random',np.zeros(s.n))]:
        for cap in (25,50,75):
            add(tag+str(cap),mask_top(signal,cap/100,s.tie))
    return result


def main():
    data=json.load(gzip.open(sys.argv[1]))
    files=json.load(gzip.open(sys.argv[2]))
    previous=json.load(open('supplement.json'))
    results={}
    for ds in ('im2gps3k','yfcc4k','yfcc26k'):
        src=data[ds]
        if ds!='yfcc26k':
            t0=files['fp16'][ds]
            assert t0['sha']==previous[ds]['sha_t0_fp16']
            for r in src['rows']:r['Q'].append(t0['rows'][r['id']][2:])
        s=Split(src,ds)
        h=s.med(C+[X,V])
        a=np.where((s.d(s.A,h)>25)&(s.d(h,X)<750),h,s.A)
        skip=~need_n(s,a)
        p=candidate(s)
        assert not np.isin(p[skip],N).any()
        assert np.array_equal(p[skip],scale(s,a,rule='off',fine=500)[skip])
        out=results[ds]={'n':s.n,'candidate_n_geo':int((~skip).sum()),'results':{}}
        print(ds,'same candidate N',out['candidate_n_geo'],flush=True)
        if not s.hasQ:continue
        if ds=='im2gps3k':dev=s
        for label,seen,extra in [('zero_to_5',[],Q),('T0_to_6',[19],Q),('three_to_5',Q[:3],Q[3:])]:
            res=route(dev,s,seen,extra,ds=='im2gps3k')
            if label!='T0_to_6':
                assert res['all']['net']==json.load(open(ds+'_expanded.json'))['results']['X_off']['net']
            else:assert res['all']['net']==previous[ds]['results']['T0_N5_off']['net']
            for k,v in res.items():
                out['results'][label+'_'+k]=v
                if k in ('all','net50','stop'):
                    print(ds,label,k,v['net'],v['calls'],v['n_geo'],round(v['macro'],3),round(v['random_pp'],3),round(v['random_p'],4),flush=True)
    Path('budget.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':main()
