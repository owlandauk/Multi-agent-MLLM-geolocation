"""Fix the correction and two-stage planner before evaluating the disjoint cohort."""
from likely7 import *
from check7 import center

NEW=ROOT/'locked3'
NEW.mkdir(exist_ok=True)
def version():
    h=hashlib.sha256(stamp().encode())
    for module in ('signals7','contrast7','corroborate7','observe7','pilot7','names_first7','decision8','chance7','likely7','lock8','bootstrap7'):
        h.update(Path(__file__).with_name(module+'.py').read_bytes())
    return h.hexdigest()
def five_medoid(b):
    def index(row):
        pts=[tuple(p) for p in row[1:6] if np.isfinite(p).all()]
        if not pts:return 8
        pick=center.__globals__['medoid'](pts)
        return next(j for j in range(1,6) if tuple(row[j])==pick)
    return np.array([index(row) for row in b.P])

def run8(name):
    b=cohort7(name)
    i=b.i
    fixed={};dynamic={}
    p,u,_=forecast(name)
    mask=first_wave(b)
    post=updated(b,p)
    z=obs(b)
    def cal(prob):
        return [((prob-np.eye(8)[z])**2).sum(1)[~mask].mean(),-np.log(prob[i,z].clip(1.e-10))[~mask].mean()]
    metrics=np.array([cal(w) for w in [p,post]])
    for s,d in product([0,1],repeat=2):
        tag=str(s)+str(d)
        t=actions(b,s,d)
        fixed['C'+tag]=(b.q[2*s+d],t)
        q,now,n=route7(b,post,u,s,d)
        dynamic[tag+'1']=(q,n,t)
        dynamic[tag+'0']=(now,n,t)
        if s*d:
            fixed['B11']=(b.q[3],outcomes(b,1,1))
            fixed['five']=(b.q[3],np.tile(five_medoid(b),(4,1)))
            unc,_,nn=route7(b,p,u)
            dynamic['unc']=(unc,nn,t)
            # Same initial purchases, with no value for either future or immediate responses.
            dynamic['react']=(immediate(b,1,1)+5*mask,n,t)
            dynamic['no_geo']=(q,n,fixed['B11'][1])
            assert np.array_equal(decide(visible(b)),t[2*b.v+b.paid,i])
    pack=dict(fkeys=list(fixed),dkeys=list(dynamic),digest=digest(),model=version(),metrics=metrics,mask=mask)
    for k,(q,t) in fixed.items():pack['q'+k]=q;pack['t'+k]=t
    for k,(q,r,t) in dynamic.items():
        pack['q'+k]=q;pack['n'+k]=r;pack['t'+k]=t
        m=routes(b,q,r)
        assert np.all(m[mask]>=2) and (m//2).sum()==b.vlim and (m%2).sum()==b.nlim
        sel=t[m,i]
        assert not np.any((sel==8)|((sel==7)&(m<2))|((sel>=9)&(m%2==0)))
    folder=NEW/name
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder/'arms.npz',**pack)
    print(name,version()[:10],flush=True)

if __name__=='__main__':
    for ds in sys.argv[1:]:run8(ds)
