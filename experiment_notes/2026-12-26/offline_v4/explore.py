"""Exploratory follow-up after seeing the broad suite. No independent replication claim."""
from replay import *
from combined import variant
from scipy.stats import binomtest


def alternatives(s):
    # A country-level M is an area clue. Keep V3 unless nearby predictions corroborate A.
    a,m=s.A,s.M
    country=s.con&~s.mcity
    stable=s.supports(a,C,750)>=3
    xok=s.d(X,a)<750
    vok=(s.d(V,a)<750)&(s.street[:,V]|s.city[:,V])
    other=(s.d(X,m)<1500)|(s.d(V,m)<1500)
    reject={'both':xok&vok,'any':xok|vok,'any_stable':(xok|vok)&stable,
            'majority':(stable&xok)|(vok&stable)|(vok&xok),
            'anchor':stable&~other,'v3':np.zeros(s.n,bool)}
    vetoes={k:np.where(country&mask,s.fallback,s.base) for k,mask in reject.items()}
    for k,j in vetoes.items():yield 'area_'+k,j
    for k,p in vetoes.items():
        # This is proximity to the FINAL choice rather than to the initial medoid.
        for r in [25,100,200]:
            use=s.street[:,V]&(s.d(V,p)<=r)
            fine=np.where(use,V,p)
            yield f'localV_{k}_{r}',fine
            # Coarse points are allowed to nominate a nearby direct or city prediction.
            rough=country&(p==m)
            j=p.copy()
            for idx in [G,B,X]:
                valid=s.city[:,G] if idx==G else True
                j=np.where(rough&(s.d(idx,m)<=750)&valid,idx,j)
            yield f'localM_{k}_{r}',np.where(s.street[:,V]&(s.d(V,j)<=r),V,j)
            # If X and A agree at city scale, X can replace a broad, unsupported estimate.
            j=np.where((s.d(X,p)<25)&~use,X,p)
            yield f'localX_{k}_{r}',np.where(use,V,j)
    # Symmetric corroboration between two direct models for distant, nongranular conflicts.
    for r in [200,750,1500]:
        for n in (1,2,3):
            vote=(s.supports(X,C,750)>=n)&(s.d(G,X)<=r)&(s.d(X,a)>2000)&(s.d(a,G)>2000)
            for k in ('v3','any','majority'):
                p=vetoes[k]
                j=np.where(vote&~s.con,X,p)
                yield f'geo_{k}_{r}_{n}',np.where((s.d(V,j)<100)&s.street[:,V],V,j)
    for cols,label in [(C+[X],'direct'),(C+[X,V],'plusV'),(C+[X,G],'plusG')]:
        h=s.med(cols)
        for t in (25,200,750,2500):
            j=np.where((s.d(a,h)>t)&(s.d(h,X)<750),h,a)
            for rule in ('all','redirect','city'):
                yield f'anchor_{label}_{t}_{rule}',scale(s,j,rule=rule,fine=500)


def run(tag,data,keys=None):
    s=Split(data[tag],tag)
    res={};fold={}
    for k,j in alternatives(s):
        res[k]=summary(s,j)
        if keys is None:
            delta=s.hit(j).astype(int)-s.h0
            fold[k]=[delta[s.fold==i].sum(0).tolist() for i in range(5)]
        elif k in keys.values():
            res[k].update(uncertainty(s.hit(j).astype(int)-s.h0,None))
    if keys is None:
        keys={}
        for family in ['area','localV','localM','localX','geo','anchor']:
            options=[k for k in res if k.startswith(family+'_')]
            keys[family]=max(options,key=lambda k:score(res[k]['net']))
        keys['overall']=max(res,key=lambda k:score(res[k]['net']))
        # Stability criterion rewards no loss across photographer groups.
        keys['stable']=max(res,key=lambda k:(min(min(z) for z in fold[k]),*score(res[k]['net'])))
    print(tag,len(res),[(k,res[k]['net']) for k in dict.fromkeys(keys.values())],flush=True)
    Path(tag+'_explore.json').write_text(json.dumps(dict(selected=keys,fold=fold,results=res)))
    return keys


if __name__=='__main__':
    data=json.load(gzip.open(sys.argv[1]))
    keys=run('im2gps3k',data)
    freeze={'source':sha(__file__),'deps':codehash(),'chosen':keys}
    f=Path('explore_plan.json')
    if f.exists():assert json.loads(f.read_text())==freeze
    else:f.write_text(json.dumps(freeze,indent=2))
    for k in ('yfcc4k','yfcc26k'):run(k,data,keys)
