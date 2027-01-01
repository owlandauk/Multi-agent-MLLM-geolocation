"""Reallocate both calls per photographer bootstrap, with paired random numbers."""
from correlated_eval import *
import json, hashlib, sys, os

def take(m,order,target):
    cnt=m[order]
    out=np.empty_like(cnt)
    out[order]=np.minimum(cnt,np.maximum(0,target-cnt.cumsum()+cnt))
    return out

def resample(b,reps=4000,seed=30001228):
    first,plans=planners(b)
    bank=outcomes(b)
    n=len(b.i)
    vorders=[np.lexsort((b.tieid,-s)) for s in first]
    def order(s):return np.lexsort((np.tile(b.tieid,2),-s.T.ravel()))
    el=b.eligible.T.ravel()
    po=order(b.prior)
    keys=list(dict.fromkeys((j,k) for j,k,h in ARMS.values()))
    orders={key:order(plans[key[1]]) for key in keys}
    before=bank[:,::2]-b.med
    diff=bank[:,1::2]-bank[:,::2]
    base=before.reshape(3,2*n,5)
    delta=diff.reshape(3,2*n,5)
    ib=np.flatnonzero(base.any((0,2)))
    ix=np.flatnonzero(delta.any((0,2)))
    base=base[:,ib].astype(int)
    delta=delta[:,ix].astype(int)
    ranks={k:np.argsort(o)[ix] for k,o in orders.items()}
    _,g=np.unique(b.group,return_inverse=True)
    ng=int(g.max()+1)
    rng=np.random.default_rng(seed)
    result=np.empty((reps+1,len(ARMS),5))
    for it in range(reps+1):
        m=np.ones(n,int) if not it else np.bincount(rng.integers(ng,size=ng),minlength=ng)[g]
        count=int(m.sum())
        target=round(b.limit*count/n)
        vs=round(int(b.vquota)*count/n)
        xs=round(int(b.xquota)*count/n)
        starts={}
        calls={}
        for j,o in enumerate(vorders):
            v=take(m,o,vs)
            weight=np.concatenate((m-v,v))
            starts[j]=weight[ib]@base
            pool=take(weight*el,po,xs)
            assert pool.sum()>=target
            available=pool[ix]
            for key,seq in orders.items():
                if key[0]!=j:continue
                end=pool[seq].cumsum()[ranks[key]]
                calls[key]=np.minimum(available,np.maximum(0,target+available-end))
        for t,(j,k,h) in enumerate(ARMS.values()):
            net=starts[j][h]+calls[j,k]@delta[h]
            if not it:
                sel=schedule(b,first[j],plans[k])
                assert np.array_equal(net,(bank[h,sel,b.i]-b.med).sum(0))
            result[it,t]=net*100/count
    return result

def run(name,combos):
    folder=OUT/name
    folder.mkdir(exist_ok=True,parents=True)
    sha=hashlib.sha256(np.__version__.encode())
    for file in ('correlated_routing','correlated_boot','correlated_eval','dep_data','adv_screen','rel_model','rel_post','cross_base','adv_model','cross_final','cross_eval','reliability','stopping'):
        sha.update(Path(__file__).with_name(file+'.py').read_bytes())
    for c in combos:
        b=cohort(name,c)
        digest=sha.copy()
        for key in ('group','tie','D','a','city','specific','street','prior','eligible','q','idx','med','hit','limit','vquota','xquota'):
            digest.update(getattr(b,key).tobytes() if hasattr(getattr(b,key),'tobytes') else str(getattr(b,key)).encode())
        file=folder/(c+'.npz')
        if file.exists():
            with np.load(file) as z:
                if str(z['digest'])==digest.hexdigest():continue
        d=resample(b)
        tmp=file.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,d=d,digest=digest.hexdigest(),groups=b.group,tie=b.tie,n=len(b.i),X=b.limit,V=int(b.vquota))
        tmp.replace(file)
        print(name,c,flush=True)

def summarize(name):
    rows=[]
    for c in COMB:
        with np.load(OUT/name/(c+'.npz')) as z:
            if rows:
                assert np.array_equal(z['tie'],tie) and np.array_equal(z['groups'],groups)
            rows.append(z['d'])
            tie,groups=z['tie'],z['groups']
            n,x,v=map(int,(z['n'],z['X'],z['V']))
    d=np.mean(rows,axis=0)
    def pair(values):
        return dict(point=values[0].tolist(),pp=float(values[0].mean()),win5=float((values[1:].min(1)>1.e-10).mean()),
            ci=np.percentile(values[1:].mean(1),[2.5,97.5]).tolist(),
            ci2500=np.percentile(values[1:,4],[2.5,97.5]).tolist(),
            win=float((values[1:].mean(1)>1.e-10).mean()))
    out=dict(n=n,X=x,V=v,photographers=len(np.unique(groups)),q5=pair(d[:,0]),
             combos=int(sum(row[0,0].min()>0 for row in rows)),arms={k:pair(d[:,0]-d[:,t]) for t,k in enumerate(ARMS) if t},
             previous=pair(d[:,list(ARMS).index('old')]))
    (OUT/name/'paired.json').write_text(json.dumps(out))
    print(name,out['q5']['point'],out['q5']['win5'],out['arms']['neutral']['pp'],flush=True)
    return out

if __name__=='__main__':
    name=sys.argv[1]
    if sys.argv[2:]==['summary']:summarize(name)
    else:
        run(name,sys.argv[2:] or COMB)
        if len(sys.argv)==2:summarize(name)
