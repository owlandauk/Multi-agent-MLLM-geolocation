"""Paired, simultaneous evaluation. Benchmark labels are accessed only after routing."""
from freeze import verify
from check_regional import *
from pathlib import Path
DIR=Path(__file__).resolve().parent
def run(ds):
    raw=data(ds)
    t,_,ps,_=regional_plans(ds,raw)
    s=archive().split(ds)
    assert np.array_equal(s.ids,raw['ids'])
    assert np.array_equal(s.H[:,X],raw['x_hit'])
    assert np.array_equal(s.H[:,B],s.hit(B))
    out={}
    subsets={'all':np.ones(s.n,bool)}
    if 'mask_no_dev_or_4k_author' in raw:subsets['authors']=raw['mask_no_dev_or_4k_author']
    for label,mask in subsets.items():
        key=ds+'_'+label
        QUOTAS[key]=tuple(round(mask.mean()*v) for v in QUOTAS[ds])
        bank={k:t[k][mask] for k in ('hit','ref','group','ids','tie','eligible')}
        v,x,el=schedule_scores(key,bank,*[a[mask] for a in ps['main'][:3]])[-1]
        h=hits(bank,v,x).astype(int)
        if label=='all':assert np.array_equal(h,hits(t,*ps['main'][-1]))
        r=dict(n=len(h),V=int(v.sum()),X=int(x.sum()),N=int(raw['refn'][mask].sum()),accuracy=(100*h.mean(0)).round(5).tolist())
        for name,other in [('bare7',s.H[mask,B]),('bare32',s.H[mask,X]),('medoid',s.hit(s.A)[mask]),('hierarchy',s.H[mask,V]),('v3',bank['ref'])]:
            d=paired(h-other,bank['group'])
            r[name]=dict(acc=(100*other.mean(0)).round(5).tolist(),**d)
            if name in ('bare7','bare32','v3'):print(key,name,np.round(d['pp'],2),round(d['macro'],3),d['macro95'],flush=True)
        print('full',np.round(r['accuracy'],2))
        out[key]=r
    return out
if __name__=='__main__':
    verify()
    out={}
    for ds in [DEV]+TEST:out.update(run(ds))
    (DIR/'bare.json').write_text(json.dumps(out,indent=1))

