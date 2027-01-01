"""Shared cluster resampling across all draws. Never pool draws as independent data."""
from rel_post import *
from rel_model import channels
def matched(b):
    n=len(b.i)
    v=[channels(*feat(b,np.full(n,j,bool))) for j in (0,1)]
    plans={k:np.column_stack([z[k] for z in v]) for k in MODES if k!='previous'}
    plans['previous']=plans['agreement']
    return plans
def top(m,order,target):
    counts=m[order]
    out=np.empty_like(counts)
    out[order]=np.minimum(counts,np.maximum(0,target-counts.cumsum()+counts))
    return out

MODES=('gain_inactive','neutral','agreement','moves','consensus','gain_divided','previous','pivot')
def rep(b,reps=4000,seed=30001228,modes=MODES):
    keys=matched(b)
    n=len(b.i)
    _,g=np.unique(b.group,return_inverse=True)
    ng=int(g.max()+1)
    rng=np.random.default_rng(seed)
    vorder=np.lexsort((b.tieid,-b.q))
    def rank(s):return np.lexsort((np.tile(b.tieid,2),-s.T.ravel()))
    poolorder=rank(b.prior)
    orders=[rank(keys[k]) for k in modes]
    h=b.hit[b.i,revised(b)]
    stop=[h[2*j]-b.med for j in (0,1)]
    gain=np.concatenate([h[2*j+1]-h[2*j] for j in (0,1)])
    nz=np.flatnonzero(gain.any(1))
    mat=gain[nz].astype(int)
    sparse=[(sel,d[sel].astype(int)) for d in stop for sel in [np.flatnonzero(d.any(1))]]
    old=b.hit[b.i,decisions(b)]
    assert np.array_equal(old[::2],h[::2])
    oldgain=np.concatenate([old[2*j+1]-old[2*j] for j in (0,1)])
    nz=np.flatnonzero(gain.any(1)|oldgain.any(1))
    mat=gain[nz].astype(int)
    before=oldgain[nz].astype(int)
    ranks=[np.argsort(o)[nz] for o in orders]
    draws=np.empty((reps+1,len(modes),5))
    v3=np.empty((reps+1,5))
    offset=(b.med-b.ref).astype(int)
    quota=int(b.xquota)
    for it in range(reps+1):
        m=np.ones(n,int) if not it else np.bincount(rng.integers(ng,size=ng),minlength=ng)[g]
        count=int(m.sum())
        v3[it]=100*(m@offset)/count
        v=top(m,vorder,round(int(b.vquota)*count/n))
        el=np.r_[(m-v)*b.eligible[:,0],v*b.eligible[:,1]]
        pool=top(el,poolorder,round(quota*count/n))
        budget=round(b.limit*count/n)
        assert pool.sum()>=budget
        base=sum(w[i]@M for w,(i,M) in zip((m-v,v),sparse))
        cnt=pool[nz]
        for j,o in enumerate(orders):
            prev=pool[o].cumsum()[ranks[j]]-cnt
            diff=base+np.minimum(cnt,np.maximum(0,budget-prev))@(before if modes[j]=="previous" else mat)
            draws[it,j]=100*diff/count
            if it==0:
                x=pick(b,keys[modes[j]],b.pool,b.limit)
                assert np.array_equal(diff,((old if modes[j]=="previous" else h)[2*b.v+x,b.i]-b.med).sum(0))
    return draws,v3
def summarize(d,v):
    eps=1e-10
    comp=d[:,0]-d[:,1]
    result=dict(q5=d[0,0].tolist(),v3=(d[0,0]+v[0]).tolist(),diff=comp[0].tolist(),
        win5=float((d[1:,0].min(1)>eps).mean()),winv3=float(((d[1:,0]+v[1:]).min(1)>eps).mean()),
        coarse_ci=np.percentile(d[1:,0,4],[2.5,97.5]).tolist())
    for j,k in enumerate(MODES[1:],1):
        diff=d[:,0]-d[:,j]
        macro=diff.mean(1)
        result[k]=dict(pp=float(macro[0]),win=float((macro[1:]>eps).mean()),ci=np.percentile(macro[1:],[2.5,97.5]).tolist(),
              by_radius=diff[0].tolist(),coarse=float(diff[0,4]),coarse_ci=np.percentile(diff[1:,4],[2.5,97.5]).tolist())
    return result
def checkpoint(b,ds,c):
    """Reuse completed paired draws only for identical evidence, labels and code."""
    import hashlib, os
    root=Path(__file__).resolve().parent
    sha=hashlib.sha256(np.__version__.encode())
    for name in ('rel_boot','rel_model','rel_post','reliability','adv_model',
                 'adv_screen','cross_final','cross_base','cross_eval','cross_subset','stopping'):
        sha.update((root/(name+'.py')).read_bytes())
    for key in ('tie','group','q','prior','eligible','med','ref','D','hit','idx','city',
                'specific','street','a','limit','vquota','xquota'):
        x=np.ascontiguousarray(getattr(b,key))
        assert not x.dtype.hasobject
        sha.update(str((key,x.shape,x.dtype)).encode())
        sha.update(x.tobytes())
    folder=root/'.paired_cache'
    folder.mkdir(exist_ok=True)
    file=folder/(ds+'_'+c+'_'+sha.hexdigest()+'.npz')
    if file.exists():
        with np.load(file,allow_pickle=False) as z:
            return z['draws'],z['offset']
    d,v=rep(b)
    tmp=file.with_suffix('.'+str(os.getpid())+'.tmp.npz')
    np.savez_compressed(tmp,draws=d,offset=v)
    tmp.replace(file)
    return d,v


def validate(ds):
    runs=[]; rows={}
    for c in COMB:
        b=load(ds,c) if ds!=DS[3] else subset(c)
        if runs:
            assert np.array_equal(tie,b.tie) and np.array_equal(groups,b.group)
            assert np.array_equal(offset,b.med-b.ref)
        else:
            tie,groups,offset=b.tie,b.group,b.med-b.ref
        d,v=checkpoint(b,ds,c)
        # Reproduce the single-pass screen with V masked on a row-by-row basis.
        current=channels(*feat(b,b.v))
        h=b.hit[b.i,revised(b)]
        for j,k in enumerate(MODES):
            if k=='previous':continue
            x=pick(b,current[k],b.pool,b.limit)
            point=100*(h[b.v*2+x,b.i]-b.med).mean(0)
            assert np.allclose(point,d[0,j]), (ds,c,k,point,d[0,j])
        runs.append(d)
        rows[c]=dict(**summarize(d,v),n=len(b.i),X=b.limit,V=int(b.vquota))
        if ds!=DS[3]:
            prev=json.loads(Path(__file__).with_name('adv_'+ds+'.json').read_text())[c]
            assert np.allclose(d[0,6],prev['q5'])
            assert np.mean(d[1:,6].min(1)>1.e-10)==prev['win5']
    rows['average']=summarize(np.mean(runs,axis=0),v)
    Path(__file__).with_name('rel_'+ds+'.json').write_text(json.dumps(rows,indent=1))
    print(ds,rows['average']['win5'],rows['average']['neutral'],flush=True)
if __name__=='__main__':
    import sys
    for ds in sys.argv[1:]:validate(ds)
