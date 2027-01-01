"""Reproducible evaluation of preselected paths. No policy receives this cache."""
from marginal import *
from check import sha,ARCHIVE,LOCK,state,context45,relation,choose,rank,fuse,opinions
from robust42 import F37
import hashlib,os
DIR=Path(__file__).resolve().parent
def digest():
    h=hashlib.sha256(LOCK.encode())
    for root in (ROOT/'calibration44',ROOT/'calibration45'):
        for p in sorted(root.glob('*.py')):h.update(p.read_bytes())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()
def outcome(ds):
    b=source(ds)[0]
    def branch(a):
        s=state(ds,np.full(len(b.i),a))
        x=context45(ds,s);tr=relation(ds,s,x)
        v44=rank(ds,s,fuse(opinions(s)))[0]
        pts={'v43':s.old,'v44':v44}
        for sl in [True,False]:
            for dst in [True,False]:
                j=choose(s,x,tr,sl,dst)
                pts[str(int(sl))+str(int(dst))]=s.q[b.i,j]
        gt=load(ds)[0].gt
        from cache43 import geo,RADII
        oracle=(geo(s.q,gt[:,None])[:,:,None]<=RADII).any(1)
        vals={k:hits(ds,q) for k,q in pts.items()}
        assert all((h<=oracle).all() for h in vals.values())
        vals['oracle']=oracle.astype(np.int8)
        return vals
    folder=DIR/'evaluation_cache';folder.mkdir(exist_ok=True)
    file=folder/(ds+'_'+digest()[:12]+'.npz')
    if not file.exists():
        assert sha(ARCHIVE.read_bytes())==LOCK
        rows=[branch(i) for i in range(4)]
        data={k:np.stack([r[k] for r in rows]) for k in rows[0]}
        with np.load(F37/ds/'arms.npz') as z:
            ix=z['tC11']
            for a in range(4):
                assert not np.any((ix[a]==8)|((ix[a]==7)&(a<2))|((ix[a]>=9)&(a%2==0)))
            data['C11']=load(ds)[0].hit[b.i,ix]
        tmp=file.with_suffix(f'.{os.getpid()}.npz')
        np.savez_compressed(tmp,**data,tie=b.tie)
        tmp.replace(file)
    with np.load(file) as z:
        np.testing.assert_array_equal(z['tie'],b.tie)
        data={k:z[k] for k in z.files if k!='tie'}
    m,p=freeze(ds)
    np.testing.assert_array_equal(data['v43'][m,b.i],hits(ds,p))
    return data
if __name__=='__main__':
    for ds in ('disjoint','im2gps3k','yfcc4k','complete'):
        data=outcome(ds)
        print(ds,data['11'].shape,flush=True)
