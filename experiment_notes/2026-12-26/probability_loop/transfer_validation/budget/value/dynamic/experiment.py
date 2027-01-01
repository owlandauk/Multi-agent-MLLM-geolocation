"""Finite two-acquisition model with a posterior terminal decision on new X sites."""
from bank import *

def update(b,m=None):
    """Update P(V|context) using only a prepaid uniform fifth of V, never X.
    Match response frequencies within broad regions with a Dirichlet prior."""
    pilot=(b.tieid%5==0)
    h=b.ctx[:,0]
    group=h[pilot]
    w=np.ones(len(group)) if m is None else m[pilot]
    count=np.bincount(group*6+b.z[pilot],weights=w,minlength=14*6).reshape(14,6)
    exp=np.stack([np.bincount(group,weights=w*v,minlength=14) for v in b.p[pilot].T],1)
    # Marginal odds correction, followed by renormalization within each context.
    factor=(count+1)/(exp+1)
    p=b.p*factor[h]
    return p/p.sum(1,keepdims=True),pilot

def expect(p,stat):
    return np.einsum('ij,ijk->ik',p,stat)

def option(b,p,post=False,closed=False):
    """For each symbol use the conditional posterior to compare accepting a new
    location to keeping the old prediction. In the integral the common P(o)
    cancels. No observed X is used here. On skip-V, marginalize BEFORE max."""
    def solve(joint):
        accept=np.ones(joint.shape,bool)
        if post:accept[...,1:]=joint[...,1:]>0
        if closed:accept[...,1:]=False
        return (joint*accept).sum(-1),accept
    skip,first=solve(expect(p,b.stats[:,:,27:31]))
    later,second=solve(b.stats[:,:,35:39])
    return np.where(b.eligible[:,0],skip,0),later,first,second

def model(b,p=None,post=False,closed=False,price=.01):
    if p is None:p=b.p
    s,t,first,second=option(b,p,post,closed)
    q,myopic=bellman(p,s,b.stats[:,:,16],t,price)
    # Counterfactual X order for each path. The path with z is used only on V.
    x=np.column_stack([s,t[b.i,b.z]])
    return SimpleNamespace(q=q,myopic=myopic,x=x,second=second,first=first)

def outcomes(b,r=None):
    if r is None:return b.out
    # This operation is confined to the terminal replay and never passed to a planner.
    accept0=r.first[b.i,b.actual[:,39].astype(int)]
    accept1=r.second[b.i,b.z,b.actual[:,40].astype(int)]
    out=b.out.copy()
    for j,take_new in enumerate([accept0,accept1]):
        out[2*j+1,~take_new]=out[2*j,~take_new]
    return out

def actions(b,vkey,xkey):
    return ref.schedule(b,vkey,xkey)

def evaluate(b,vkey,xkey,r=None):
    act=actions(b,vkey,xkey)
    return (outcomes(b,r)[act,b.i]-b.med).sum(0)

def variants(b):
    def score(q,x,r=None):return evaluate(b,q,x,r)
    base=b.ranks[:,:,0]
    y={key:score(b.vscore,b.ranks[:,:,j]) for j,key in enumerate(['dv','frozen','neutral','consensus','agreement'])}
    for online in (False,True):
        p,pilot=update(b) if online else (b.p,np.zeros(len(b.i),bool))
        tag='pilot.' if online else ''
        for post in (False,True):
            k=tag+('post.' if post else '')
            r=model(b,p,post)
            a=100.*pilot
            y[k+'pure']=score(a+r.q,r.x,r)
            y[k+'myopic']=score(a+r.myopic,r.x,r)
            y[k+'neutral']=score(a+r.q,b.ranks[:,:,2],r)
            y[k+'static']=score(a+b.vscore,base,r)
            for s in (0.2,1.):
                x=base+s*r.x
                for title,q in [('look',r.q),('now',r.myopic),('future',r.q-r.myopic),('flat',0.)]:
                    y[k+title+str(s)]=score(a+b.vscore+s*q,x,r)
    return y

def sweep(func=variants):
    arr=[[func(read(ds,c)) for c in COMB] for ds in DS]
    return {k:np.array([[v[k] for v in group] for group in arr]) for k in arr[0][0]}

def display(y,baseline='dv'):
    for k in y:
        dist=y[k]-y[baseline]
        z=dist.mean(1)
        print(k,z.sum(1).round(1),'broad',z[:,-1].round(1),'worst',z.min(1).round(1))

if __name__=='__main__':display(sweep())
