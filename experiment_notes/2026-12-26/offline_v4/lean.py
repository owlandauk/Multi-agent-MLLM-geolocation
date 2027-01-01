"""Follow-up only. Test the no-consensus arm in development and check sensitivity."""
from check_budget import inputs, masked
from budget import *


def main():
    data=json.load(gzip.open(sys.argv[1]))
    ext=json.load(gzip.open(sys.argv[2]))
    dev=inputs('im2gps3k',data,ext)
    train=before(dev,[19])
    y=suite(dev,[19],Q)[-1]
    result={}
    for ds in ('im2gps3k','yfcc4k'):
        oof=ds=='im2gps3k'
        s=dev if oof else inputs(ds,data,ext)
        test=before(s,[19])
        a,b,lo,hi,_=suite(s,[19],Q)
        def lean(anchor):return scale(s,anchor,x=False,rule='off',fine=500)
        h,l=lean(b),lean(a)
        real=s.hit(h).astype(int)-s.hit(l)
        rows={}
        for seed in range(SEED,SEED+(1 if oof else 10)):
            value=np.zeros(s.n)
            for fold in (range(5) if oof else [-1]):
                tr=dev.fold!=fold
                dst=s.fold==fold if oof else np.ones(s.n,bool)
                reg=ExtraTreesRegressor(n_estimators=96,min_samples_leaf=24,max_features=.65,n_jobs=2,random_state=seed)
                reg.fit(train[tr],y[tr])
                value[dst]=reg.predict(test[dst]).mean(1)
            use=value>.001
            p=np.where(use,h,l)
            if seed!=SEED:
                rows['seed_'+str(seed)]=summary(s,p)
                continue
            city=np.where(use,hi,lo)
            assert summary(s,city)['net']==json.load(open('budget.json'))[ds]['results']['T0_to_6_stop']['net']
            m=masked(masked(s,np.ones(s.n,bool),[X]+N),~use,Q)
            final=m.med(C+[19]+Q)
            assert np.all(s.valid(final)|s.valid(G))
            assert np.array_equal(scale(m,final,x=False,rule='off',fine=500),p)
            if not oof:
                with gzip.open('budget_hits.csv.gz','rt') as f:
                    assert [int(r['extra_q5']) for r in csv.DictReader(f)]==use.astype(int).tolist()
                assert summary(s,p)['net']==json.load(open('ablate.json'))['results']['routed_off_500']['net']
            with gzip.open(ds+'_lean_hits.csv.gz','wt') as f:
                w=csv.writer(f)
                w.writerow(['dataset','row_hash','extra_q5','v3','city','lean','all_six'])
                for i in s.i:
                    codes=[''.join(map(str,s.H[i,j[i]].astype(int))) for j in (s.base,city,p,h)]
                    w.writerow([ds,s.ids[i],int(use[i]),*codes])
            spread=mask_top(s.spread(a,C+[19]),use.mean(),s.tie)
            q5=lean(s.med(C+Q))
            rows['no_N_no_X']=r=paired(s,p,s.base)
            r.update(calls=int(use.sum()),samples=1+5*use.mean(),n_geo=0,
                     random_pp=float(((use-use.mean())[:,None]*real).mean()*100),
                     random_p=random_test(real,use))
            rows['all_six']=paired(s,h,s.base)
            rows['T0_only']=paired(s,l,s.base)
            rows['Q5_only']=paired(s,q5,s.base)
            rows['spread_same_budget']=paired(s,np.where(spread,h,l),s.base)
            r['vs']={key:paired(s,p,q) for key,q in [('city',city),('all_six',h),('Q5_only',q5),('spread',np.where(spread,h,l))]}
            print(ds,r['net'],r['macro'],r['random_pp'],r['random_p'],flush=True)
            for k,v in r['vs'].items():print(k,v['net'],v['macro'],v['macro_ci'],flush=True)
        result[ds]=dict(n=s.n,results=rows)
    Path('lean.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
