"""Finite action replay accounting for correlation of samples within a prompt."""
from routing import (HERE,ROOT,Reader,DEV,TEST,lock,sha,init,meta,paired,pp,by_radius,write_csv,
                     state,sensor,C,N,X,Q,T,interval,np,json,gzip,csv,sys,gc)
from validation import stripped
from sequential import entropy

def load_model(s):
    cand,ok,d,b0,u=state(s)
    ch=np.stack([sensor(d,ok,t) for t in (750.,200.)],axis=1)
    assert np.allclose(ch.sum(-1),1)
    return np.array(cand),ok,b0,u,ch

def observe(s,rows,cols,j,cand,ok):
    dist=s.D[rows,cols][:,cand]
    table=np.where(ok[rows],dist,np.inf)
    obs=table.argmin(1)
    missing=~s.ok[rows,cols]
    if j==1:missing|=~s.city[rows,cols]
    obs[missing]=len(cand)
    return obs,table.min(1)

def decode(cand,b,u):
    return cand[(u@b[:,:,None])[:,:,0].argmax(1)]

def policy(s,model,alpha=None,fixed=None,freeze=None,information=False,clip=False):
    cand,ok,b0,u,base=model
    b=b0.copy()
    inputs=[C[3:],N]
    counts=np.zeros((s.n,2),int)
    history=np.zeros((s.n,2,len(cand)+1),int)
    trace=np.empty((s.n,4),int)
    distant=np.zeros((s.n,2),int)
    repeats=np.zeros((s.n,2),int)
    for t in range(4):
        # Integrate the latent categorical likelihood using a Dirichlet prior
        # of total strength alpha, separately for each source and hypothesis.
        L=base if alpha is None else (alpha*base+history[:,:,None,:])/(alpha+counts[:,:,None,None])
        assert np.allclose(L.sum(-1),1)
        if fixed is not None:
            action=np.full(s.n,int(t>=fixed))
        elif freeze is not None:
            action=freeze[:,t]
        else:
            joint=L*b[:,None,:,None]
            if information:
                value=entropy(joint.sum(axis=2))-(b[:,None,:]*entropy(L)).sum(axis=2)
            else:
                value=(u[:,None,:,:]@joint).max(axis=2).sum(axis=-1)-(u@b[:,:,None])[:,:,0].max(axis=1)[:,None]
            assert value.min()>-1e-6
            action=np.where(counts<np.array([3,5]),value,-np.inf).argmax(1)
        trace[:,t]=action
        for j,source in enumerate(inputs):
            rows=s.i[action==j]
            cols=np.asarray(source)[counts[rows,j]]
            obs,dmin=observe(s,rows,cols,j,cand,ok)
            far=(obs<len(cand))&(dmin>(750.,200.)[j])
            distant[rows,j]+=far
            if clip:obs[far]=len(cand)
            repeats[rows,j]+=(obs<len(cand))&(history[rows,j,obs]>0)
            b[rows]*=L[rows,j,:,obs]
            b[rows]/=b[rows].sum(axis=-1,keepdims=True)
            history[rows,j,obs]+=1
            counts[rows,j]+=1
    assert np.allclose(b.sum(1),1)
    return decode(cand,b,u),trace,dict(draws=counts,blank=history[:,:,-1],far=distant,repeats=repeats)

def report(s,reader):
    group,masks=meta(s,reader)
    model=load_model(s)
    cand,ok,b0,u,ch=model
    start=decode(cand,b0,u)
    prior=s.hit(start).astype(int)
    # Check every baseline decision against the independent first replay.
    with gzip.open(ROOT/(s.tag+'_hits.csv.gz'),'rt') as f:raw=list(csv.DictReader(f))
    assert [r['hashed_id'] for r in raw]==s.ids.tolist()
    def check(key,j):
        if 'seq_'+key not in raw[0]:
            ref=json.loads((ROOT/(s.tag+'_audit.json')).read_text())['results']['seq_'+key]
            assert by_radius(s.hit(j))==ref['acc']
            return
        expected=np.array([list(map(int,r['seq_'+key])) for r in raw])
        assert np.array_equal(expected,s.hit(j)),key
    check('prior',start)
    original,trace,diag=policy(s,model)
    check('voi',original)
    old=s.hit(original).astype(int)
    hist={}
    for j,key in enumerate(['direct','name']):
        hist[key]={k:int(v[:,j].sum()) for k,v in diag.items()}
    y=s.H[:,cand,:].copy()&ok[:,:,None]
    hist['oracle_coverage']=by_radius(y.any(axis=1))
    hist['initial']=by_radius(prior)
    hist['original']=by_radius(old)
    hist['strata']={}
    for k,mask in [('repeated_name',diag['repeats'][:,1]>0),
                   ('far_name',diag['far'][:,1]>0),
                   ('other', (diag['far'][:,1]==0)&(diag['repeats'][:,1]==0))]:
        hist['strata'][k]=dict(n=int(mask.sum()),net=(old-prior)[mask].sum(0).tolist(),
                                total_pp=pp((old-prior)*mask[:,None]))
    # No label or unused-branch fields in the planner.
    clean=stripped(s,[X]+([*Q,19] if s.hasQ else []))
    cs=load_model(clean)
    out={}
    rows=[]
    for label,alpha,clip in [('independent',None,False),('urn',1.,False),
                             ('urn_weak',4.,False),('urn_strong',.25,False),
                             ('reject_far',None,True),('urn_reject_far',1.,True)]:
        fixed=[]
        for k in range(4):
            j=policy(s,model,alpha,fixed=k,clip=clip)[0]
            if label=='independent' and k in [0,3]:check('name' if not k else 'direct',j)
            fixed.append(s.hit(j).astype(int))
        expected=sum(w*h for w,h in zip([1,4,6,5],fixed))/16.
        p,choices,counts=policy(s,model,alpha,clip=clip)
        if label in ('independent','urn'):
            cp,ct,_=policy(clean,cs,alpha)
            assert np.array_equal(cp,p) and np.array_equal(ct,choices)
        q=s.hit(p).astype(int)
        alloc=counts['draws'][:,0]
        freq=np.bincount(alloc,minlength=4)/s.n
        same=sum(w*h for w,h in zip(freq,fixed))
        # Replay the original actions with only the belief update changed.
        revised=s.hit(policy(s,model,alpha,freeze=trace,clip=clip)[0]).astype(int)
        # With exchangeable updates, reversing the input order leaves the posterior unchanged
        # except for numerical ties in the final argmax. Count any affected hit vectors.
        canonical=np.stack(fixed,axis=1)[s.i,alloc]
        tie_count=int(np.any(canonical!=q,axis=1).sum())
        stats=dict(dataset=s.tag,model=label,n=s.n,direct_per_image=round(float(alloc.mean()),4),
                   vs_prior=pp(q-prior),vs_independent=pp(q-old),update_only=pp(revised-old),
                   replan=pp(q-revised),vs_random=pp(q-expected),vs_same_mix=pp(q-same),
                   vs_direct3=pp(q-fixed[3]),vs_two_each=pp(q-fixed[2]),vs_V3=pp(q-s.h0),
                   changed_order_hits=tie_count)
        stats.update({f'acc_{t}':v for t,v in zip(T,by_radius(q))})
        rows.append(stats)
        out[label]=dict(fixed_vs_prior=[pp(h-prior) for h in fixed],allocation=freq.tolist(),
                        by_radius=by_radius(q-old),vs_original=paired(q-old,group))
        if label=='urn':
            out[label]['vs_random_ci']=interval(q-expected,group)
            out[label]['vs_fixed_direct3']=paired(q-fixed[3],group)
            out[label]['vs_prior']=paired(q-prior,group)
            out[label]['vs_original_subsets']={k:pp((q-old)[m]) for k,m in masks.items()}
        print(s.tag,label,*[round(stats[k],4) for k in ('vs_prior','vs_independent','vs_random','vs_direct3')],flush=True)
    ref=json.load(open(ROOT/'random_controls.json'))[s.tag]['all']['voi']['macro']
    assert np.isclose(rows[0]['vs_random'],ref)
    return dict(observed=hist,experiments=out),rows

def record():
    return dict(code=sha(__file__),main='Dirichlet predictive, concentration 1 per action. Compare independent VOI, exact random, 3+1 and STOP at zero.',
        context='After observing the independent planner regress on YFCC4k. All sets are exploratory.',
        other='Sensitivity to concentration 0.25, 4 and abstaining on out-of-radius observations.',
        previous=sha(ROOT/'locked.json'))

if __name__=='__main__':
    dest=HERE/'correlated_lock.json'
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
        values[ds],rows=report(s,reader)
        table.extend(rows)
        del s
        gc.collect()
    write_csv('correlated.csv',table)
    (HERE/'correlated.json').write_text(json.dumps(values,indent=2,allow_nan=False))

