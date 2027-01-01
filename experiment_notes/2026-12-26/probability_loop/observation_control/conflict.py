"""Second round after the first transfer. Score disagreement on the rows where X is discretionary."""
from compare import *
from model import x_value

def signals(e,s,mv,response,posterior):
    # All quantities are observable before X. A coarsely geocoded G votes only at 2500 km.
    n=len(mv)
    ring=s['p'].cumsum(1)[:,:3]
    g=kernel(e.g)
    strength=np.where(e.city[:,None],1.,np.array([0.,0.,1.]))*(e.g<1e5)[:,None]
    # Aggregate at the same three radii. Use signed, opposing *committed* support.
    def clash(p,q):
        return np.maximum(0.,-(2*p-1)*(2*q-1))
    kg=(strength*clash(ring,g)).mean(1)
    kv=np.zeros(n)
    kgv=np.zeros(n)
    duplicate=np.zeros(n)
    imp=np.zeros(n)
    ids=np.flatnonzero(mv)
    valid=response.distance<1e5
    vv=kernel(response.distance)
    reliability=np.where(response.street,1.,np.where(response.city,.75,.33))*valid
    kv[ids]=clash(ring[ids],vv).mean(1)*reliability
    kgv[ids]=(clash(g[ids],vv)*strength[ids]).mean(1)*reliability
    duplicate[ids]=((response.agreement<200)&valid).astype(float)
    imp[ids]=abs(posterior[ids]-s['p'][ids]).sum(1)/2.
    return dict(geo=kg,V=kv,V_G=kgv,any=1-(1-kg)*(1-kv)*(1-kgv),
                novel=kv*(1-duplicate),agreement=kv*duplicate,revision=imp,
                surprise=1.-s['px'].max(1),uncertain=s['u'].mean(1))

def allocation(b,quota,c=SELECT,mode='none',weight=0.,policy='same',mask_override=None,ablate=None):
    e,s,q=setup(b,c)
    mv=take(q,np.ones(len(q),bool),e.tie,quota[0]) if mask_override is None else mask_override
    eligible=np.where(mv,b['eligible'][:,1],b['eligible'][:,0])
    resp=paid_response(b,mv)
    post=update_stage(e,s,mv,resp,c['channel'],c['feedback'])
    score=x_value(post,s['lx'])
    if policy in ('fixedX','halfX'):
        base=x_value(post,np.broadcast_to(LX,s['lx'].shape))
        score=base if policy=='fixedX' else .5*(score+base)
    if mode!='none':
        f=signals(e,s,mv,resp,post)
        score=score+weight*f[mode]
    if c['protect']:score=score+(np.ptp(score)+1)*e.city
    mx=take(score,eligible,e.tie,quota[1])
    return mv,mx,eligible,post,score

def table_for(ds,b):
    e,s,q=setup(b,SELECT)
    mv=take(q,np.ones(len(q),bool),e.tie,QUOTAS[ds][0])
    eligible=np.where(mv,b['eligible'][:,1],b['eligible'][:,0])
    resp=paid_response(b,mv)
    post=update_stage(e,s,mv,resp,SELECT['channel'],SELECT['feedback'])
    f=signals(e,s,mv,resp,post)
    rows=[]
    ref=route4(ds,b,SELECT)
    for model in ['same','halfX','fixedX']:
        baseline=x_value(post,s['lx'])
        base=x_value(post,np.broadcast_to(LX,s['lx'].shape))
        q0=dict(same=baseline,halfX=.5*(baseline+base),fixedX=base)[model]
        for kind in ['none',*f]:
            for weight in ([0.] if kind=='none' else [-.2,-.05,.05,.2]):
                score=q0.copy()
                if kind!='none':score+=weight*f[kind]
                score=score+(np.ptp(score)+1)*e.city
                mx=take(score,eligible,e.tie,QUOTAS[ds][1])
                rt=(mv,mx,eligible,post,score)
                z=row(ds,b,f'{model}_{kind}_{weight}',rt)
                z.update(mode=kind,weight=weight,model=model,swaps=int((ref[1]!=mx).sum()//2))
                rows.append(z)
    return rows

if __name__=='__main__':
    out=[]
    for ds in [DEV]+TEST:
        rows=table_for(ds,data(ds))
        out.extend(rows)
    output('conflict.csv',out)

