"""Validate scalar callback dispatch on every image. Check an Im2GPS3K-only cutoff."""
from dispatch import locate,choose_hierarchy,spread,haversine
from staged import (ROOT,HERE,Reader,DEV,TEST,lock,sha,init,meta,paired,pp,by_radius,write_csv,
                    np,json,gzip,csv,sys,gc,prepare,recalc,T)
import staged,routing,two_branches,correlated

def go(s,reader,cutoff):
    rows=reader.data[s.tag]['rows']
    group,masks=meta(s,reader)
    inputs=[[r['B'],*r['C']] for r in rows]
    dist=np.array([spread(c) for c in inputs])
    chosen=choose_hierarchy(inputs,[r['tie'] for r in rows])
    assert len(chosen)==round(.9*len(inputs))
    quota=np.array([i in chosen for i in s.i])
    if cutoff is None:cutoff=float(dist[quota].max())
    threshold=dist<=cutoff
    full=np.ones(s.n,bool)
    skip=np.zeros(s.n,bool)
    cols={'batch_quota':quota,'dev_distance':threshold,'always':full,'never':skip}
    results={}
    refs={}
    for key in ('batch_quota','always','never'):
        mn,policy=prepare(s,cols[key])
        mx=policy['supported']
        j=recalc(s,cols[key],mx,mn)[0]
        refs[key]=(s.P[s.i,j],s.hit(j),cols[key],mx,mn)
    with gzip.open(HERE/(s.tag+'_staged.csv.gz'),'rt') as f:raw=list(csv.DictReader(f))
    assert [r['id'] for r in raw]==s.ids.tolist()
    for flag,key in [(False,'never'),(True,'always')]:
        h=[]
        branch=[]
        for i,r in enumerate(rows):
            calls=[]
            def request(code):
                assert code in ('V','N','X') and code not in calls
                calls.append(code)
                return r[code]
            p=locate(inputs[i],r['G'],flag,request)
            ref=refs[key][0][i]
            assert ((p is None and np.isnan(ref).all()) or np.array_equal(ref,p)),(i,key)
            err=haversine(*p,*r['gt']) if p else float('inf')
            h.append([int(err<=t) for t in T])
            branch.append([int(j in calls) for j in ('V','X','N')])
        h=np.array(h)
        branch=np.array(branch)
        assert np.array_equal(h,refs[key][1])
        assert np.array_equal(branch,np.stack(refs[key][2:],axis=1))
        results[flag]=h,branch
    def select(mask):
        return tuple(np.where(mask[:,None],a,b) for a,b in zip(results[True],results[False]))
    h,branch=select(quota)
    assert np.array_equal(h,refs['batch_quota'][1])
    for key,mask in [('supported_90_fixed',quota),('supported_100_fixed',full)]:
        h,branch=select(mask)
        assert np.array_equal(h,np.array([list(map(int,r[key+'_hits'])) for r in raw]))
        assert np.array_equal(branch,np.array([[int(r[key+'_'+k]) for k in ('V','X','N')] for r in raw]))
    out={'n':s.n,'scalar_matches':2*s.n,'batch_threshold':float(dist[quota].max()),'dev_threshold':cutoff}
    for k,m in cols.items():
        h,branch=select(m)
        out[k]=dict(calls=branch.sum(0).tolist(),accuracy=by_radius(h),
                    vs_V3=paired(h-s.h0,group),vs_always=paired(h-results[True][0],group))
    # Exact random allocation under the same V quota. Other branch counts are outcomes.
    p=float(quota.mean())
    rand_h,rand_calls=(p*a+(1-p)*b for a,b in zip(results[True],results[False]))
    out['batch_quota']['vs_uniform_V']=pp(select(quota)[0]-rand_h)
    out['batch_quota']['expected_uniform_calls']=rand_calls.sum(0).tolist()
    # Do thresholds transfer to small randomly ordered inference batches?
    rng=np.random.default_rng(20261227)
    effects=[]
    for _ in range(100):
        perm=rng.permutation(s.n)
        m=np.zeros(s.n,bool)
        for start in range(0,s.n,100):
            batch=perm[start:start+100]
            ix=np.lexsort((s.tie[batch],dist[batch]))
            m[batch[ix[:round(.9*len(batch))]]]=True
        hits,calls=select(m)
        net=(hits-s.h0).sum(0)
        effects.append([int((net>0).all()),pp(hits-s.h0),int(calls[:,1].sum()),*net.tolist()])
    out['batches_100']=dict(orderings=len(effects),all_five_wins=sum(row[0] for row in effects),
        columns=['macro_pp','X_calls',*map(str,T)],quantiles_05_50_95=np.percentile(np.array(effects)[:,1:],[5,50,95],axis=0).tolist())
    print(s.tag,'quota',out['batch_quota']['calls'],'fixed km',out['dev_distance']['calls'],
          out['dev_distance']['vs_V3']['net'],'batch wins',out['batches_100']['all_five_wins'],flush=True)
    return out,cutoff

if __name__=='__main__':
    assert __debug__ and json.loads((ROOT/'locked.json').read_text())==lock()
    for module,dest in [(routing,'routing'),(two_branches,'joint'),(correlated,'correlated'),(staged,'staged')]:
        assert module.record()==json.loads((HERE/(dest+'_lock.json')).read_text())
    reader=Reader()
    values={}
    cutoff=None
    for ds in [DEV]+TEST:
        s=init(reader.split(ds))
        values[ds],cutoff=go(s,reader,cutoff)
        del s
        gc.collect()
    (HERE/'validation.json').write_text(json.dumps(values,indent=2,allow_nan=False))

