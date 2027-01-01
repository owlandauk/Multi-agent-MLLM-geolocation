"""Actual branch requirements of the selected 90% route. Verify by redacting skipped outputs."""
from two_branches import (ROOT,HERE,Reader,DEV,TEST,lock,sha,init,meta,paired,pp,by_radius,write_csv,
                     interval,prior_and_score,rank,C,G,V,X,N,Q,B,T,np,json,gzip,csv,sys,gc,copy,
                     earlier,stripped,medfast,scale)
from certify import intervals

def hidden(s,columns):
    t=stripped(s,([*Q,19] if s.hasQ else []))
    for j,m in columns.items():
        t.ok[m,j]=False
        t.P[m,j]=np.nan
        t.D[m,j,:]=t.D[m,:,j]=1e6
        t.street[m,j]=t.city[m,j]=False
        t.cc[m,j]=t.src[m,j]=''
        t.post[m,j]=0.
    if any(j in N for j in columns):
        t.M=medfast(t,N)
        t.support=t.supports(t.M,N,750)
        t.mcity=np.any((t.distcols(t.M,N)<1e-6)&t.city[:,N],axis=1)
    return t

def need_names(s,b):
    # If G is missing with a valid anchor, no consensus can trigger.
    return np.where(s.valid(b),s.valid(G)&(s.d(G,b)>=1250.-1e-5),~s.valid(G))

def baseline(s):
    # Execute C, G, V first. Call N only for possible consensus or fallback.
    n=need_names(s,s.A)
    consensus=n&(s.support>=3)&(s.d(s.A,s.M)>2000)&(s.d(G,s.M)<=750)
    far=s.city[:,G]&(s.d(s.A,G)>1000)
    x=s.valid(s.A)&~consensus&((s.d(s.A,V)>200)|far)
    return x,n

def certify_v(s):
    # For A or any possible medoid H of C + V + one additional point, prove
    # that V will be selected even before X, N are revealed.
    with np.errstate(invalid='ignore'):
        bounds=intervals(s,C+[V],1,[V,G])
    supported=((s.d(V,G)<=100)&s.city[:,G])|(s.supports(V,C,100)>=2)
    radius=np.where(s.street[:,V]&supported,500.,200.)
    av=s.d(s.A,V)
    ag=s.d(s.A,G)
    # H replaces A only within 750 km of X, ruling out the far override for H.
    # A remains possible. Rule out the far override for A explicitly.
    safe_a=(~s.city[:,G])|(ag<=1000.)|(av>200.)
    near_v=(av<=radius)&(bounds[V][1]<radius)
    # No consensus if d(b,G)<1250, by the triangle inequality.
    no_con=(~s.valid(G))|((ag<1250.-1e-5)&(bounds[G][1]<1250.))
    return s.valid(s.A)&s.valid(V)&near_v&safe_a&no_con

def anchor(s):
    h=medfast(s,C+[X,V])
    return np.where((s.d(s.A,h)>25)&(s.d(h,X)<750),h,s.A)

def evaluate(s,reader):
    group,masks=meta(s,reader)
    nall=np.ones(s.n,bool)
    bx,bn=baseline(s)
    reduced=hidden(s,{X:~bx,**{j:~bn for j in N}})
    assert np.array_equal(reduced.original(),s.base)
    bx2,bn2=baseline(reduced)
    assert np.array_equal(bx,bx2) and np.array_equal(bn,bn2)
    del reduced
    # Ranking reads only C. The hash breaks exact ties.
    score=prior_and_score(s)[1]['tight']
    v=rank(score,.9,s.tie)
    w=hidden(s,{V:~v})
    ref=earlier(w)
    # A full prospective execution with V denied to 10% of rows.
    forced=certify_v(w)
    assert np.all(ref[forced]==V)
    n=need_names(w,anchor(w))&~forced
    x=~forced
    del w
    # Both X and N wholly absent at certification time.
    blind=hidden(s,{V:~v,X:nall,**{j:nall for j in N}})
    assert np.array_equal(certify_v(blind),forced)
    assert np.array_equal(prior_and_score(blind)[1]['tight'],score)
    del blind
    # Deny every unused response, including derived name medoid and support count.
    live=hidden(s,{V:~v,X:~x,**{j:~n for j in N}})
    assert np.array_equal(need_names(live,anchor(live))&~forced,n)
    computed=earlier(live)
    assert np.array_equal(computed,ref)
    del live
    # Compare against an expectation over all allocations of the same V count.
    all_active=earlier(s)
    never=earlier(hidden(s,{V:nall}))
    assert np.array_equal(ref,np.where(v,all_active,never))
    h=s.hit(ref).astype(int)
    matched=v.mean()*s.hit(all_active)+(1-v.mean())*s.hit(never)
    rec={'n':s.n,'V3':dict(V=s.n,X=int(bx.sum()),name_draws=int(5*bn.sum())),
         'selected':dict(V=int(v.sum()),X=int(x.sum()),name_draws=int(5*n.sum())),
         'changed_after_redaction':int(np.sum(computed!=ref)),
         'acc':by_radius(h),'vs_V3':paired(h-s.h0,group),
         'vs_all_hierarchy':paired(h-s.hit(all_active),group),
         'vs_random_V':dict(macro=pp(h-matched),ci=interval(h-matched,group)),
         'fixed_original_selection':{k:paired((h-s.h0)[m],group[m]) for k,m in masks.items()}}
    # Verify an independently produced decision record, per image.
    with gzip.open(HERE/(s.tag+'_joint.csv.gz'),'rt') as f:raw=list(csv.DictReader(f))
    assert [r['id'] for r in raw]==s.ids.tolist()
    assert np.array_equal(h,np.array([list(map(int,r['previous_3' if flag else 'previous_1'])) for r,flag in zip(raw,v)]))
    with gzip.open(HERE/(s.tag+'_branches.csv.gz'),'wt') as f:
        writer=csv.writer(f)
        writer.writerow(['id','V3_X','V3_N','V','X','N','score','ties'])
        for i in s.i:
            writer.writerow([s.ids[i],int(bx[i]),int(bn[i]),int(v[i]),int(x[i]),int(n[i]),score[i],s.tie[i]])
    return rec

if __name__=='__main__':
    assert __debug__ and json.loads((ROOT/'locked.json').read_text())==lock()
    reader=Reader()
    values={}
    for ds in [DEV]+TEST:
        s=init(reader.split(ds))
        r=values[ds]=evaluate(s,reader)
        print(ds,r['V3'],r['selected'],r['vs_V3']['net'],r['vs_V3']['macro95'],flush=True)
        del s
        gc.collect()
    (HERE/'lazy.json').write_text(json.dumps(values,indent=2,allow_nan=False))

