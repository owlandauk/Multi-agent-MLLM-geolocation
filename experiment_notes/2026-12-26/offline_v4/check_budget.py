"""Independent decision replay for T0 then sample, including masked inputs and fixed seeds."""
from budget import *


def inputs(ds,raw,j):
    t0=j['fp16'][ds]
    assert t0['sha']==json.load(open('supplement.json'))[ds]['sha_t0_fp16']
    for r in raw[ds]['rows']:
        r['Q'].append(t0['rows'][r['id']][2:])
    return Split(raw[ds],ds)


def masked(s,rows,cols):
    m=copy.copy(s)
    r=np.flatnonzero(rows)
    at=np.ix_(r,cols)
    for k,value in [('P',np.nan),('src',''),('ok',False),('cc',''),('city',False),('street',False)]:
        arr=getattr(s,k).copy()
        arr[at]=value
        setattr(m,k,arr)
    m.D=s.D.copy()
    m.D[at]=1e6
    m.D[np.ix_(r,np.arange(m.D.shape[1]),cols)]=1e6
    m.M=m.med(N)
    m.support=m.supports(m.M,N,750)
    m.mcity=np.any((m.distcols(m.M,N)<1e-6)&m.city[:,N],axis=1)
    return m


def run():
    data=json.load(gzip.open(sys.argv[1]))
    ext=json.load(gzip.open(sys.argv[2]))
    dev=inputs('im2gps3k',data,ext)
    s=inputs('yfcc4k',data,ext)
    train=before(dev,[19])
    y=suite(dev,[19],Q)[-1]
    test=before(masked(s,np.ones(s.n,bool),[X]+N+Q),[19])
    assert np.array_equal(test,before(s,[19]))
    a,b,lo,hi,real=suite(s,[19],Q)
    report={'seeds':{}}
    for seed in range(SEED,SEED+10):
        reg=ExtraTreesRegressor(n_estimators=96,min_samples_leaf=24,max_features=.65,n_jobs=2,random_state=seed)
        reg.fit(train,y)
        value=reg.predict(test).mean(1)
        use=value>.001
        p=np.where(use,hi,lo)
        r=summary(s,p)
        r.update(calls=int(use.sum()),random_pp=float(((use-use.mean())[:,None]*real).mean()*100))
        report['seeds'][seed]=r
        if seed!=SEED:continue
        ref=json.load(open('budget.json'))['yfcc4k']['results']['T0_to_6_stop']
        assert all(r[k]==ref[k] for k in ('fixes','breaks','calls'))
        m=masked(s,np.ones(s.n,bool),[X])
        m=masked(m,~use,Q)
        final=m.med(C+[19]+Q)
        assert np.array_equal(final,np.where(use,b,a))
        do_n=need_n(m,final)
        m=masked(m,~do_n,N)
        assert int(do_n.sum())==ref['n_geo']
        assert np.array_equal(p,scale(m,final,rule='city',fine=500,x=False))
        with gzip.open('budget_hits.csv.gz','wt') as f:
            w=csv.writer(f)
            w.writerow(['row_hash','score','extra_q5','need_n5','v3','t0_only','all_six','routed'])
            for i in s.i:
                codes=[''.join(map(str,s.H[i,j[i]].astype(int))) for j in (s.base,lo,hi,p)]
                w.writerow([s.ids[i],round(value[i],9),int(use[i]),int(do_n[i]),*codes])
        spread=mask_top(s.spread(a,C+[19]),use.mean(),s.tie)
        report['vs']={k:paired(s,p,q) for k,q in [('V3',s.base),('all_six',hi),('only_T0',lo),
                        ('spread_same_k',np.where(spread,hi,lo)),('no_T0_N5_off',variant(s,True,X))]}
        for k,r in report['vs'].items():
            print(k,r['net'],round(r['macro'],4),r['macro_ci'],flush=True)
    print([(k,v['calls'],round(v['macro'],4)) for k,v in report['seeds'].items()])
    Path('budget_checks.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':run()
