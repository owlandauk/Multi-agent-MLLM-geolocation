"""Finite two-decision POMDP, with historical episodes as static hidden states.
The surrogate utility is agreement with a mixture of unrevealed and revealed
donor views. It is not a calibrated probability of hitting ground truth.
"""
from belief import *
from memory43 import BASE,COST

def surrogate(v,p):
    # Only for disjoint historical observations, never evaluated on target queries.
    # Group repeated views; avoid giving one family a vote per sample.
    x=np.concatenate([v.initial,p.branches[:,1:3],p.full[:,None],p.guided[:,None]],1)
    groups=np.array([0]*6+[1,1,1,0,2])
    d=geo(x[:,:,None],x[:,None])
    w=np.isfinite(x).all(2)/((d<=25)&(groups[:,None]==groups)).sum(2).clip(1)
    for k in range(3):
        part=groups==k
        w[:,part]/=w[:,part].sum(1,keepdims=True).clip(1)
    w[:,groups==2]*=.5
    w/=w.sum(1,keepdims=True).clip(1)
    def score(y):
        distance=geo(y[:,None],x)
        return (w*((distance[:,:,None]<=RADII).mean(2))).sum(1)
    return score

def memory(source,replies,target,sl=True,dst=True):
    keep=~(np.isin(source.group,target.group)|np.isin(source.ids,target.ids))
    assert keep.any()
    ctx=context(source,replies)
    utility=surrogate(source,replies)
    base=utility(replies.branches[:,0])
    pairs=[(a,b) for a in ACTIONS for b in following(a)]
    values={}
    for mask in set(a|b for a,b in pairs):
        pool=visible(source,replies,source.i,mask)
        values[mask]=utility(terminal(pool,sl,dst).pos)-base
    sym={a:outcome(source,replies,a,source.i) for a in ACTIONS}
    # Each table carries joint mass, then unnormalized conditional utilities
    # for stop and each legal continuation. No response from the target.
    data={a:np.column_stack([np.ones(len(keep))]+[values[a|b] for b in following(a)])[keep] for a in ACTIONS}
    return NS(ctx=ctx[keep],z={a:q[keep] for a,q in sym.items()},data=data,n=int(keep.sum()))

def predict(bank,x,local=True):
    out={}
    for a in ACTIONS:
        def tally(col,n):
            v=bank.data[a]
            counts=np.zeros((n,5,v.shape[1]))
            np.add.at(counts,(col,bank.z[a]),v)
            return counts
        m=tally(np.zeros(bank.n,int),1)/bank.n
        if local:
            for train,test in zip(bank.ctx.T,x.T):
                rows=tally(train,int(max(train.max(),test.max()))+1)[test]
                m=(rows+32*m)/(rows[:,:,0].sum(1)[:,None,None]+32)
        out[a]=np.broadcast_to(m,(len(x),*m.shape[1:]))
        assert np.allclose(out[a][:,:,0].sum(1),1)
    return out

def prices(cost):
    return {0:0.,N:COST[1],V:COST[2],F:cost['full'],P:cost['plan'],Z:cost['guided']}

def bellman(model,c,lam,depth=2):
    # Q2(a) = -λc(a) + Σ_z P(z|a) max_b [E(U_ab-U0 | z,a)-λc(b)].
    # The first continuation is stopping with the current best coordinate.
    q=[];branches={};spend=[]
    for a in ACTIONS:
        h=model[a];mass=h[:,:,0];cont=np.array(following(a))
        posterior=h[:,:,1:]/mass[:,:,None].clip(1.e-15)
        net=posterior-lam*np.array([c[b] for b in cont])
        choice=net.argmax(2) if depth==2 else np.zeros_like(mass,int)
        q.append((mass*np.take_along_axis(net,choice[:,:,None],2)[:,:,0]).sum(1)-lam*c[a])
        spend.append(c[a]+(mass*np.array([c[b] for b in cont])[choice]).sum(1))
        branches[a]=NS(actions=cont,net=net,choice=choice)
    return np.column_stack(q),np.column_stack(spend),branches

def shadow(model,c,budget,depth):
    lo,hi=0.,2./min(v for v in c.values() if v>0)
    for _ in range(27):
        mid=(lo+hi)/2
        q,counts,_=bellman(model,c,mid,depth)
        k=q.argmax(1)
        used=(counts[np.arange(len(k)),k]*(q.max(1)>0)).sum()
        if used>budget:lo=mid
        else:hi=mid
    return hi

def score_action(v,p,ids,mask,sl,dst):
    pool=visible(v,p,ids,mask)
    return terminal(pool,sl,dst)

def run(v,p,bank,cost,budget,depth=2,local=True,sl=True,dst=True,floor=.001):
    if budget<0:raise ValueError('negative budget')
    c=prices(cost)
    model=predict(bank,context(v,p),local)
    # A hard cap alone can assign zero price to redundant queries. Charge
    # a minimum of .001 average-scale surrogate utility per wall second.
    lam=max(floor,shadow(model,c,budget,depth))
    q,expected,branches=bellman(model,c,lam,depth)
    a=np.zeros(len(v.i),int);b=a.copy()
    # Hard batch cap, deterministic ties. First actions use only BCG.
    order=np.argsort(-q.max(1),kind='stable')
    left=budget
    for i in order:
        for j in np.argsort(-q[i],kind='stable'):
            act=ACTIONS[j]
            if q[i,j]<=1.e-12:break
            if c[act]<=left and (act!=P or c[act]+c[Z]<=left):
                a[i]=act;left-=c[act];break
    gain=np.zeros(len(a))
    idx=np.zeros(len(a),int)
    for act in ACTIONS:
        ids=v.i[a==act]
        if not len(ids):continue
        obs=outcome(v,p,act,ids)
        h=branches[act]
        z=h.net[ids,obs]
        k=h.choice[ids,obs]
        gain[ids]=z[np.arange(len(ids)),k]-z[:,0]
        idx[ids]=h.actions[k]
    for i in np.argsort(-gain,kind='stable'):
        if gain[i]>1.e-12 and c[idx[i]]<=left:
            b[i]=idx[i];left-=c[b[i]]
    result=execute(v,p,a,b,c,sl,dst)
    assert result.spend<=budget+1.e-6
    result.price=lam
    result.first_q=q
    result.second_value=gain
    return result

def execute(v,p,a,b,c,sl=True,dst=True):
    assert np.all((b!=Z)|(a==P))
    assert np.all((a==0)|(a!=b))
    mask=a|b
    pos=np.zeros((len(a),2));selected=np.zeros(len(a),int)
    score=np.full((len(a),10),-np.inf)
    for m in np.unique(mask):
        ids=v.i[mask==m]
        result=score_action(v,p,ids,m,sl,dst)
        pos[ids]=result.pos;selected[ids]=result.selected;score[ids]=result.score
    spend=sum(c[k]*((a==k).sum()+(b==k).sum()) for k in c)
    return NS(pos=pos,selected=selected,score=score,spend=spend,a=a,b=b)

def matched(v,p,ref,cost,kind):
    # Post-hoc allocation controls: same multiset of trajectories, no
    # additional observations. They provide no information to the planner.
    conflict=1-(geo(v.initial,p.branches[:,0,None])<=200).mean(1)
    if kind=='random':idx=np.random.default_rng(4307).permutation(v.i)
    elif kind=='conflict':
        c=prices(cost)
        order=np.argsort([-c[a]-c[b] for a,b in zip(ref.a,ref.b)],kind='stable')
        idx=np.empty_like(order)
        idx[np.argsort(-conflict,kind='stable')]=order
    else:raise KeyError(kind)
    return execute(v,p,ref.a[idx],ref.b[idx],prices(cost))

def precommit(v,p,bank,cost,ref):
    # Allocate the very same action pairs with a one-shot prior. No region or
    # actual tool reply is inspected to assign a bundle. Prices cancel within pairs.
    model=predict(bank,context(v,p))
    pairs,qty=np.unique(np.column_stack([ref.a,ref.b]),axis=0,return_counts=True)
    score=np.column_stack([model[a][:,:,1+following(a).index(b)].sum(1) if a else np.zeros(len(v.i)) for a,b in pairs])
    assigned=np.full(len(v.i),-1)
    for idx in np.argsort(-score.ravel(),kind='stable'):
        i,j=divmod(idx,len(pairs))
        if assigned[i]<0 and qty[j]:
            assigned[i]=j;qty[j]-=1
    assert (assigned>=0).all() and not qty.any()
    return execute(v,p,*pairs[assigned].T,prices(cost))

def ungated(v,p,a,b):
    mask=a|b
    pos=np.empty((len(a),2));sel=np.zeros(len(a),int)
    for m in np.unique(mask):
        ids=v.i[mask==m]
        old=terminal(visible(v,p,ids,m),verify=False)
        pos[ids]=old.pos;sel[ids]=old.selected
    return pos

def macro_myopic(v,p,bank,cost,cap,floor=.001):
    """Treat plan+zoom as a single paid operation. No adaptive follow-up."""
    model=predict(bank,context(v,p))
    c=prices(cost)
    values=np.column_stack([model[a][:,:,1].sum(1) for a in (N,V,F)]+
                           [model[P][:,:,1+following(P).index(Z)].sum(1)])
    weights=np.array([c[N],c[V],c[F],c[P]+c[Z]])
    lo,hi=floor,2./weights.min()
    for _ in range(27):
        mid=(lo+hi)/2
        q=values-mid*weights
        if weights[q.argmax(1)][q.max(1)>0].sum()>cap:lo=mid
        else:hi=mid
    q=values-hi*weights
    a=np.where(q.max(1)>0,np.array(ACTIONS)[q.argmax(1)],0)
    b=np.where(a==P,Z,0)
    return execute(v,p,a,b,c)
