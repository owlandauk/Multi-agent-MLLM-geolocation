"""Third pass. Four radial states for decision-relevant information value."""
from rescue import *
from policy import opinion

# Rows are latent distance rings. V columns resolve, ambiguous, distant.
# X columns suggest local agreement, a regional correction or a distant region.
L_V=np.array([[.70,.22,.08],[.32,.42,.26],[.12,.38,.50],[.04,.21,.75]])
L_X=np.array([[.70,.20,.10],[.30,.50,.20],[.15,.50,.35],[.08,.22,.70]])

def radial(e,mode='full'):
    cdf=[]
    uncertainty=[]
    conflict=[]
    for r in [200.,750.,2500.]:
        def z(d):return 2/(1+(d/r)**2)-1.
        a,b,u=opinion(z(e.distance),e.distance<1e5,mode!='no_sl').T
        c,d,v=opinion(z(e.geo[:,None]),(e.city&(e.geo<1e5))[:,None]).T
        k=a*d+b*c
        yes=a*c+a*v+u*c
        unknown=u*v+k
        if mode=='no_dst':yes,unknown=.5*(a+c),.5*(u+v)
        if mode=='dempster':yes,unknown=yes/(1-k),u*v/(1-k)
        cdf.append(yes+.5*unknown)
        uncertainty.append(unknown)
        conflict.append(k)
    F=np.array(cdf).T
    G=np.maximum.accumulate(F,axis=1)
    p=np.diff(np.column_stack((np.zeros(len(G)),G,np.ones(len(G)))),axis=1)
    assert p.min()>-1e-10 and np.allclose(p.sum(1),1)
    return p,np.array(uncertainty).T,np.array(conflict).T,(F!=G).any(1)

def condition(p,L):
    assert np.allclose(L.sum(-1),1)
    mass=p[...,None,:]*L.T
    z=mass.sum(-1)
    post=mass/z[...,None]
    assert np.allclose((z[...,None]*post).sum(-2),p)
    return z,post

def loss(p):
    # Ranked probability score, mean Brier risk at three ordered thresholds.
    f=p.cumsum(-1)[...,:-1]
    return (f*(1-f)).mean(-1)

def solve(e,mode='full',weight=.2,alpha=1.,price=.003):
    p,u,k,_=radial(e,mode)
    def channel(L):
        M=alpha*L+(1-alpha)*L.mean(0)
        assert np.min(M)>0
        return M
    lv,lx=channel(L_V),channel(L_X)
    prob,post=condition(p,lv)
    def score_x(b):
        px,bx=condition(b,lx)
        return loss(b)-(px*loss(bx)).sum(-1)+weight*(b[...,2]*lx[2,1]+b[...,3]*lx[3,2])
    gain=loss(p)-(prob*loss(post)).sum(1)+.2*p[:,0]*lv[0,0]
    future=np.maximum(0,score_x(post)-price)
    future[:,0]=0
    q=gain+(prob*future).sum(1)-np.maximum(0,score_x(p)-price)
    if mode=='myopic':q=gain
    if mode=='support':q=p[:,0]
    if mode=='open_loop':post=np.broadcast_to(p[:,None],post.shape)
    return q,p,post,score_x

def two_scores(e,obs,mode='full',weight=.2,alpha=1.,price=.003):
    # V rank and the two potential X priorities. Only access obs for chosen V in live dispatch.
    q,p,post,fx=solve(e,mode,weight,alpha,price)
    out=post[np.arange(len(p)),obs]
    x0=fx(p)
    x1=fx(out)
    if mode=='support':x0,x1=1-p[:,0],1-out[:,0]
    return q,x0,x1

def schedule(b,info,v=.9,x=.95):
    v_score,x0,x1=info
    mv=allocate(v_score,b['tie'],np.ones(len(v_score),bool),v)
    eligible=np.where(mv,b['eligible'][:,1],b['eligible'][:,0])
    score=np.where(mv,x1,x0)
    mx=allocate(score,b['tie'],eligible,x)
    return mv,mx,eligible,None,score

def run(ds):
    b=load(ds)
    e=evidence(b)
    rows=[]
    for mode in ('full','no_sl','no_dst','myopic','open_loop','support','dempster'):
        for weight in ([0.,.1,.2,.3] if mode=='full' else [.2]):
            info=two_scores(e,b['obs'],mode,weight)
            for v in (.8,.85,.9,.95):
                for x in (.85,.9,.95,.98,1.):
                    name=f'{mode}_{weight}_{v}_{x}'
                    r=schedule(b,info,v,x)
                    entry=row(ds,b,name,r)
                    rows.append(entry)
                    if mode=='full' and weight==.2 and v==.9 and x==.95:
                        print(ds,entry['saved_X'],[entry['net_'+str(t)] for t in T],entry['mean_pp'],flush=True)
    return rows

if __name__=='__main__':
    dest=HERE/'nested_lock.json'
    stuff=dict(code=sha(__file__),comparison=sha(HERE/'rescue_lock.json'),
        motivation='A binary planner can give the same rankings as confidence. Test a proper ordered-distance loss.',
        primary='full_0.2_0.9_0.95',status='Retrospective')
    if sys.argv[1:]==['freeze']:
        with dest.open('x') as out:json.dump(stuff,out,indent=2)
        sys.exit(0)
    assert __debug__ and json.loads(dest.read_text())==stuff
    rows=[]
    for ds in [DEV]+TEST:rows.extend(run(ds))
    write('nested.csv',rows)

