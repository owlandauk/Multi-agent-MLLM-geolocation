"""Blind replay, branch isolation, stopping robustness and paired comparisons."""
from evaluate_loop import *
from certify import decide,cert
from predict import solo7,guarded_200,mixed_full
import copy
from replay import geo

def stripped(s,hide):
    a=copy.copy(s)
    for k in ('names','h0','H','gt','ids','tie','base','fold','group','mtx','fallback'):
        delattr(a,k)
    for k,val in [('P',np.nan),('post',0.),('city',False),('street',False),('ok',False),('cc',''),('src','')]:
        v=getattr(s,k).copy()
        v[:,hide]=val
        setattr(a,k,v)
    a.D=s.D.copy()
    a.D[:,hide,:]=a.D[:,:,hide]=1.e6
    init(a)
    return a

def synthetic(s):
    # Synthetic locations cover multiple scales, missing values and duplicate points.
    f=copy.copy(s)
    rng=np.random.default_rng(20261227)
    for _ in range(5):
        f.P=s.P.copy()
        f.P[:]=rng.normal(size=f.P.shape)*rng.choice([.001,.3,1.,2.,8.,25.,50.],size=(s.n,1,1))
        f.P[:,3]=f.P[:,1]+rng.normal(size=(s.n,2))
        f.P[::3,5]=f.P[::3,4]
        f.ok=(np.abs(f.P[:,:,0])<=90)&(np.abs(f.P[:,:,1])<=180)&(rng.random(s.ok.shape)>.15)
        f.P[~f.ok]=np.nan
        f.D=geo(f.P[:,:,None,:],f.P[:,None,:,:])
        f.M=medfast(f,N)
        f.support=f.supports(f.M,N,750)
        f.mcity=np.any((f.distcols(f.M,N)<1e-6)&f.city[:,N],axis=1)
        for args in (([B],C[1:],True,True,True),(C,Q,True,True),(C,Q,False,True),(C+[Q0],Q,False,False)):
            cert(f,*args)
    return 5*4*s.n

def validate(s,reader):
    group,masks=meta(s,reader)
    r=json.load(open(ROOT/(s.tag+'_audit.json')))
    guard=json.load(open(ROOT/(s.tag+'_guard.json')))
    out={}
    for fn,hide in [(solo7,[X]),(guarded_200,[])]+([(mixed_full,[Q0])] if s.hasQ else []):
        if s.hasQ and fn!=mixed_full:hide=hide+Q+[Q0]
        j=fn(s)
        a=stripped(s,hide)
        assert np.array_equal(j,fn(a))
        del a
        target=guard['results']['multi_previous_200'] if fn==guarded_200 else r['results'][fn.__name__]
        p=summary(s,j)
        assert p['fixes']==target['fixes'] and p['breaks']==target['breaks']
        h=gate.hit_vectors([tuple(s.P[i,k]) if s.ok[i,k] else None for i,k in enumerate(j)],[{'gt':g} for g in s.gt])
        assert np.array_equal(np.array([h[t] for t in T]).T,s.hit(j))
        out[fn.__name__]=j
    # Verify that the earlier four-column rule is reconstructed faithfully.
    h=medfast(s,C+[X,V])
    prev=scale(s,np.where((s.d(s.A,h)>25)&(s.d(h,X)<750),h,s.A),rule='redirect',fine=500)
    assert summary(s,prev)['acc']==guard['results']['previous']['acc']
    direct=out['guarded_200']
    changed=s.d(prev,direct)>1.e-6
    delta=s.hit(direct).astype(int)-s.hit(prev)
    note={'changed_vs_previous':int(changed.sum()),'paired_vs_previous':paired(delta,group)}
    # Replace every future draw by missing.
    # An issuance must be independent of unseen columns at every time step.
    for pref,add,x,city,vanilla in [([B],C[1:],True,True,True)]+([(C,Q,True,True,False)] if s.hasQ else []):
        for i in range(len(add)):
            with np.errstate(invalid='ignore'):
                known=pref+add[:i]
                old=decide(s,known,len(add)-i,x,city,vanilla)
                mod=copy.copy(s)
                mod.ok=s.ok.copy()
                mod.ok[:,add[i:]]=False
                mod.D=s.D.copy()
                mod.D[:,add[i:],:]=mod.D[:,:,add[i:]]=1.e6
                new=decide(mod,known,len(add)-i,x,city,vanilla)
                assert np.array_equal(old,new)
            del mod
    if s.tag==DEV:note['synthetic_certificate_comparisons']=synthetic(s)
    with gzip.open(ROOT/(s.tag+'_guard_hits.csv.gz'),'wt') as f:
        writer=csv.writer(f)
        writer.writerow(['id','group',*masks,'V3','previous','guarded_200'])
        for i in s.i:
            writer.writerow([s.ids[i],group[i],*[int(q[i]) for q in masks.values()],
                             *[''.join(map(str,s.H[i,j[i]].astype(int))) for j in (s.base,prev,direct)]])
    print(s.tag,'validated',note['changed_vs_previous'],note['paired_vs_previous']['net'],flush=True)
    return note

if __name__=='__main__':
    reader=Reader()
    notes={}
    for ds in [DEV]+TEST:
        notes[ds]=validate(init(reader.split(ds)),reader)
        gc.collect()
    dump('validation.json',notes)

