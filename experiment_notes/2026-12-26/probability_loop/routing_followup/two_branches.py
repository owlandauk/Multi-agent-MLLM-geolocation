"""Evaluate different routes with equal counts of two expensive branches."""
from routing import (ROOT,HERE,Reader,DEV,TEST,lock,sha,init,meta,paired,pp,by_radius,write_csv,
                     interval,prior_and_score,rank,C,G,V,X,N,Q,B,T,np,json,gzip,csv,sys,gc,copy)
from validation import stripped
from predict import guarded_200
from fusion import scale,medfast

def earlier(s):
    h=medfast(s,C+[X,V])
    b=np.where((s.d(s.A,h)>25)&(s.d(h,X)<750),h,s.A)
    return scale(s,b,rule='redirect',fine=500)

def variants(s):
    return {'V3':s.original(),'previous':earlier(s),'guarded':guarded_200(s)}

def mask_selected(s,mv,mx):
    t=stripped(s,([*Q,19] if s.hasQ else []))
    for j,m in [(V,mv),(X,mx)]:
        t.ok[~m,j]=False
        t.P[~m,j]=np.nan
        t.D[~m,j,:]=t.D[~m,:,j]=1e6
        t.street[~m,j]=t.city[~m,j]=False
        t.cc[~m,j]=t.src[~m,j]=''
        t.post[~m,j]=0.
    init(t)
    return t

def outcomes(s):
    optional=([*Q,19] if s.hasQ else [])
    empty=stripped(s,[V,X,*optional])
    score=prior_and_score(empty)[1]['tight']
    assert np.array_equal(score,prior_and_score(s)[1]['tight'])
    del empty
    # Allocation key 2*V + X. Remove images' unavailable sources and derived fields.
    indices={k:[] for k in ('V3','previous','guarded')}
    for code in range(4):
        t=stripped(s,optional+([] if code&2 else [V])+([] if code&1 else [X]))
        for name,val in variants(t).items():
            assert np.all(t.valid(val)|~s.valid(val))
            indices[name].append(val)
        del t
    assert np.array_equal(indices['V3'][3],s.base)
    # Independent reference per-image hits for all three full branches.
    with gzip.open(ROOT/(s.tag+'_guard_hits.csv.gz'),'rt') as f:raw=list(csv.DictReader(f))
    assert [r['id'] for r in raw]==s.ids.tolist()
    for name,val in indices.items():
        key='guarded_200' if name=='guarded' else name
        assert np.array_equal(s.hit(val[3]),np.array([list(map(int,r[key])) for r in raw]))
        indices[name]=np.stack(val,axis=1)
    # Check mixed masks using a separate row-by-row redaction path.
    mv=rank(score,.5,s.tie)
    for mx in [~mv,np.ones(s.n,bool)]:
        t=mask_selected(s,mv,mx)
        for name,val in variants(t).items():
            assert np.array_equal(val,indices[name][s.i,2*mv+mx])
        del t
    return score,indices

def settings(score,tie):
    n=len(tie)
    all_rows=np.ones(n,bool)
    for p in (0.,.25,.5,.75,.9,1.):
        top=rank(score,p,tie)
        yield 'hierarchy_top',top,all_rows
        yield '32B_bottom',all_rows,rank(-score,p,tie)
        yield 'exclusive',top,~top
    yield 'exclusive_reversed',rank(-score,.5,tie),~rank(-score,.5,tie)
    yield 'both_top',rank(score,.5,tie),rank(score,.5,tie)
    yield 'both_bottom',rank(-score,.5,tie),rank(-score,.5,tie)
    yield 'both_off',~all_rows,~all_rows

def analyze(s,reader):
    group,masks=meta(s,reader)
    score,indices=outcomes(s)
    full={k:s.H[s.i[:,None],v].astype(int) for k,v in indices.items()}
    table=[]
    diagnostics={}
    for subset,mask in masks.items():
        tie=s.tie[mask]
        gtgroup=group[mask]
        d=diagnostics[subset]={}
        for name,hits in full.items():
            h=hits[mask]
            n=len(h)
            ref=s.h0[mask].astype(int)
            direct=s.H[mask,B].astype(int)
            modes=d[name]={}
            for kind,mv,mx in settings(score[mask],tie):
                mix=2*mv+mx
                obs=h[np.arange(n),mix]
                probs=np.bincount(mix,minlength=4)/n
                rand=(probs[None,:,None]*h).sum(1)
                dv=obs-ref
                cov=obs-h[:,3]
                r=dict(dataset=s.tag,sample=subset,n=n,rule=name,assignment=kind,
                       n_hierarchy=int(mv.sum()),n_32B=int(mx.sum()),n_joint=int((mx&mv).sum()),
                       vs_V3=pp(dv),vs_direct7=pp(obs-direct),vs_both=pp(cov),vs_random=pp(obs-rand),
                       all5=int((dv.sum(0)>0).all()))
                for k,v in [('accuracy',by_radius(obs)),('net_V3',dv.sum(0).tolist()),
                            ('net_both',cov.sum(0).tolist()),('vs_random',by_radius(obs-rand))]:
                    r.update({f'{k}_{t}':x for t,x in zip(T,v)})
                table.append(r)
                if subset=='all' and kind in ('exclusive','hierarchy_top','32B_bottom') and (
                    mv.sum()==round(.5*n) or (kind=='32B_bottom' and mx.sum()==round(.5*n))):
                    modes[kind]=dict(random_ci=interval(obs-rand,gtgroup),vs_V3=paired(dv,gtgroup),
                                     vs_full=paired(cov,gtgroup))
                    print(s.tag,name,kind,*[round(r[key],3) for key in ('vs_V3','vs_both','vs_random')],flush=True)
    with gzip.open(HERE/(s.tag+'_joint.csv.gz'),'wt') as f:
        writer=csv.writer(f)
        writer.writerow(['id','owner','score','tie',*masks,*[f'{k}_{i}' for k in full for i in range(4)]])
        for i in s.i:
            writer.writerow([s.ids[i],group[i],score[i],s.tie[i],*[int(q[i]) for q in masks.values()],
                             *[''.join(map(str,v)) for h in full.values() for v in h[i]]])
    return diagnostics,table

def record():
    return dict(code=sha(__file__),previous=sha(ROOT/'locked.json'),parent=sha(HERE/'routing.py'),
        inference=sha(ROOT/'predict.py'),main='V3 plus V for tighter half, X for everyone. Compare uniform half at fixed X.',
        secondary='V and X complementary, V for tight half and X otherwise. Compare matched random branch counts.',
        exploratory='Rank selected after separate no-X experiment. Also report two later post-hoc V3 alternatives.',
        cost='All use six direct outputs, greedy place name & five extra names. Branch counts, no GPU timings.')

if __name__=='__main__':
    dest=HERE/'joint_lock.json'
    if sys.argv[1:]==['freeze']:
        with dest.open('x') as out:json.dump(record(),out,indent=2)
        sys.exit(0)
    assert __debug__ and json.loads(dest.read_text())==record()
    assert json.loads((ROOT/'locked.json').read_text())==lock()
    reader=Reader()
    values={}
    table=[]
    for ds in [DEV]+TEST:
        s=init(reader.split(ds))
        values[ds],rows=analyze(s,reader)
        table.extend(rows)
        del s
        gc.collect()
    write_csv('joint.csv',table)
    (HERE/'joint.json').write_text(json.dumps(values,indent=2,allow_nan=False))

