"""Finite two-stage controller. A second query depends only on the paid first answer."""
from worker_agents import AGENTS,STORE,HERE,decode,sample,sha
import sys,json
sys.path.insert(0,str(HERE.parent/'controller'))
from planner import context,geo,RADII,COST,BASE,NS,surrogate
from cache43 import read,dataset
import numpy as np
BASIC=('names','address','full','plan')
ALL=BASIC+AGENTS
STOP='stop'
def load_new():
    spec=STORE/'protocol.json'
    pid=sha(spec.read_bytes())
    assert json.loads(spec.read_bytes())['script']==sha((HERE/'worker_agents.py').read_bytes())
    end=json.loads((STORE/'done.json').read_bytes())
    assert end['protocol']==pid and end['rows']==216 and len(end['files'])==9
    jobs=sample()
    obs={};cost=dict.fromkeys(AGENTS,0.)
    for j in range(0,216,24):
        path=STORE/f'{j:05d}.json'
        assert sha(path.read_bytes())==end['files'][path.name]
        q=json.loads(path.read_bytes())
        assert q['protocol']==pid and q['ids']==[r['id'] for d,r in jobs[j:j+24]]
        for k in AGENTS:
            stage=q['stages'][k]
            assert len(stage['raw'])==24
            cost[k]+=stage['wall_s']/216
            for i,text in enumerate(stage['raw']):
                d,r=jobs[j+i]
                obs.setdefault(r['id'],{})[k]=decode(k,r,text)
    assert len(obs)==216
    return obs,cost

def inputs(new):
    data,cost=read(HERE.parent/'pilot216/cache',partial=True)
    costs=dict(names=float(COST[1]),address=float(COST[2]),full=cost['full'],plan=cost['plan'],zoom=cost['guided'],stop=0.)
    if new:
        obs,extra=load_new()
        costs.update(extra)
    sets={}
    manifest={r['id']:r for d,r in sample()}
    for ds in ('im2gps3k','yfcc4k'):
        v,p,t=dataset(ds,data)
        with np.load(HERE/(ds+'_paid.npz')) as z:
            assert np.array_equal(z['ids'],v.ids)
            paid=z['paid'];codes=z['codes']
        v.base=p.branches[:,0]
        p.views=dict(names=paid[:,:5],address=paid[:,5:],full=p.full[:,None],zoom=p.guided[:,None])
        if new:
            for a in AGENTS:
                values=[]
                for i,key in enumerate(v.ids):
                    ans=obs[key][a]
                    if ans is None:ans=[np.nan]*2
                    elif a=='challenge':
                        ix=codes[i,manifest[key]['hyps'].index(ans)]
                        assert 0<=ix<7
                        ans=v.initial[i,ix]
                    values.append(ans)
                p.views[a]=np.array(values)[:,None]
        sets[ds]=(v,p,t)
    return sets,costs

# New observations are correlated hypotheses from one backbone. Each family
# is capped, and a duplicate across families is discounted. City names and
# broad terrain should not provide evidence for street-level precision.
WEIGHT={'direct':1.,'geocode':.8,'full':.65,'names':.9,'address':.65,
        'zoom':.45,'sign':.8,'road':.55,'terrain':.45,'challenge':.55}
FINE={'geocode':1,'names':1,'road':2,'terrain':3,'challenge':1}
def guard_memory(source,replies,target):
    # Recurrent defaults learned without labels. Use only basic direct samples
    # and independent whole-frame reads, with one vote per donor photographer.
    keep=~(np.isin(source.group,target.group)|np.isin(source.ids,target.ids))
    pool=np.concatenate([source.initial[:,:6],replies.full[:,None]],axis=1)[keep]
    groups=np.broadcast_to(source.group[keep,None],pool.shape[:2]).ravel()
    x=pool.reshape(-1,2)
    valid=np.isfinite(x).all(1)
    x=x[valid];groups=groups[valid]
    d=geo(x[:,None],x[None])
    return np.unique(x[((d<=.5)&(groups[:,None]!=groups)).any(1)],axis=0)

def fuse(v,p,i,path,sl=True,dst=True):
    assert 'zoom' not in path or path==('plan','zoom')
    x=v.initial[i]
    blocks=[('direct',x[:,:6]),('geocode',x[:,6:])]
    blocks.extend((a,p.views[a][i]) for a in path if a not in (STOP,'plan'))
    y=np.concatenate([v.base[i,None]]+[q for a,q in blocks],1)
    dist=geo(y[:,:,None],y[:,None])
    valid=np.isfinite(y).all(2)
    yes=no=ignorance=np.ones((*valid.shape,5))
    linear=np.zeros_like(yes)
    start=1;witness=[];new=[];prior=None
    for a,q in blocks:
        stop=start+q.shape[1]
        d=dist[:,:,start:stop]
        weight=valid[:,start:stop]*WEIGHT[a]/(d[:,start:stop]<=25).sum(2).clip(1)
        if start>1:weight*=np.where((d[:,1:start]<=25).any(1),.5,1.)
        total=weight.sum(1)[:,None,None]
        mass=((d[:,:,:,None]<=RADII)*weight[:,None,:,None]).sum(2)
        den=(total+(2 if sl else 0)).clip(1.e-12)
        b=mass/den;dis=(total-mass)/den
        b[:,:,:FINE.get(a,0)]=0;dis[:,:,:FINE.get(a,0)]=0
        yes=yes*(1-dis);no=no*(1-b);ignorance=ignorance*(1-b-dis)
        linear+=b-dis
        score=.5+.5*(yes-no if dst else linear/len(blocks))
        witness.append((d<=200).any(2))
        if a=='geocode':prior=score.copy()
        if start>=8:new.append(witness[-1])
        start=stop
    # Compare against a no-query reranking with the same candidate set.
    # An additional response must improve the relative margin over the incumbent.
    avg=np.where(valid,score.mean(2),-np.inf)
    delta=avg-avg[:,:1]
    prev=prior.mean(2)
    allowed=(delta>.025)&(delta>prev-prev[:,:1]+1.e-9)
    allowed&=(score[:,:,3:]>=score[:,:1,3:]-.025).all(2)
    allowed&=(np.sum(witness,axis=0)>=2)&(np.any(new,axis=0) if new else False)
    if hasattr(v,'defaults'):
        # A known generic city pin or a within-city change needs a direct,
        # localized independent clue. Ordinary re-reads cannot establish it.
        local=np.zeros_like(valid)
        cursor=1
        for a,q in blocks:
            if a in ('address','sign'):
                local|=(dist[:,:,cursor:cursor+q.shape[1]]<=1).any(2)
            cursor+=q.shape[1]
        frequent=(geo(y[:,:,None],v.defaults[None,None])<=.5).any(2)
        allowed&=local|((dist[:,:,0]>25)&~frequent)
    allowed[:,0]=True
    k=np.where(allowed,avg,-np.inf).argmax(1)
    r=np.arange(len(i))
    return NS(pos=y[r,k],choice=k,scores=avg,conflict=np.maximum(0,1-yes-no+ignorance)[r,k].mean(1))

def symbol(v,p,i,a):
    if a=='plan':return p.cue[i]
    q=p.views[a][i]
    d=geo(v.base[i,None],q)
    # No usable response is a distinct observation, never a distant vote.
    near=np.where(np.isfinite(d),d,np.inf).min(1)
    return np.where(np.isfinite(near),np.searchsorted([25,200,750],near),4)

def options(actions,a):
    return (STOP,)+tuple(k for k in actions if k!=a and k!='plan')+(('zoom',) if a=='plan' else ())

def forecast(w,p,v,actions,local=True):
    keep=~(np.isin(w.group,v.group)|np.isin(w.ids,v.ids))
    ids=w.i[keep]
    assert len(ids)>0
    # Only historic, disjoint episodes supply a surrogate utility. The new
    # specialists do not contribute to the proxy used to value their actions.
    utility=surrogate(w,p)
    origin=utility(w.base)
    x=context(w,NS(branches=w.base[:,None]))[ids]
    target=context(v,NS(branches=v.base[:,None]))
    model={}
    for a in actions:
        obs=symbol(w,p,ids,a)
        cont=options(actions,a)
        changes=[utility(fuse(w,p,w.i,(a,b)).pos)[ids]-origin[ids] for b in cont]
        rows=np.column_stack([np.ones(len(ids))]+changes)
        def count(s,n):
            out=np.zeros((n,5,rows.shape[1]))
            np.add.at(out,(s,obs),rows)
            return out
        m=count(np.zeros(len(ids),int),1)/len(ids)
        if local:
            for train,test in zip(x.T,target.T):
                group=count(train,int(max(train.max(),test.max()))+1)[test]
                m=(group+32*m)/(32+group[:,:,0].sum(1)[:,None,None])
        h=np.broadcast_to(m,(len(v.i),*m.shape[1:]))
        assert np.allclose(h[:,:,0].sum(1),1.)
        model[a]=h
    return model

def execute(v,p,paths,cost,sl=True,dst=True):
    pos=v.base.copy();selected=np.zeros(len(v.i),int)
    scores=np.full((len(v.i),14),np.nan)
    conflict=np.zeros(len(v.i))
    for path in sorted(set(paths)):
        i=np.array([j for j,t in enumerate(paths) if t==path])
        out=fuse(v,p,i,path,sl,dst)
        pos[i]=out.pos;selected[i]=out.choice;conflict[i]=out.conflict
        scores[i,:out.scores.shape[1]]=out.scores
    spend=sum(cost[a]+cost[b] for a,b in paths)
    return NS(pos=pos,selected=selected,scores=scores,conflict=conflict,paths=paths,spend=spend)

def route(v,p,model,cost,cap,depth=2):
    actions=tuple(model)
    def values(price):
        q=[];spend=[];policy={}
        for a,h in model.items():
            z=h[:,:,0];cont=options(actions,a);c=np.array([cost[b] for b in cont])
            u=h[:,:,1:]/z[:,:,None].clip(1.e-12)-price*c
            k=u.argmax(2) if depth==2 else np.zeros_like(z,int)
            best=np.take_along_axis(u,k[:,:,None],2)[:,:,0]
            q.append((z*best).sum(1)-price*cost[a])
            spend.append(cost[a]+(z*c[k]).sum(1))
            policy[a]=(np.array(cont)[k],best-u[:,:,0])
        return np.column_stack(q),np.column_stack(spend),policy
    lo,hi=.001,2/min(c for c in cost.values() if c>0)
    for _ in range(26):
        price=(lo+hi)/2
        q,spend,_=values(price)
        if spend[v.i,q.argmax(1)][q.max(1)>0].sum()>cap:lo=price
        else:hi=price
    q,_,pi=values(hi)
    first=np.full(len(v.i),STOP,dtype='U16');second=first.copy()
    left=cap
    for i in np.argsort(-q.max(1),kind='stable'):
        for j in np.argsort(-q[i],kind='stable'):
            a=actions[j]
            if q[i,j]<=1.e-12:break
            if cost[a]<=left:
                left-=cost[a];first[i]=a;break
    extra=np.zeros(len(first));next_action=first.copy()
    for a in actions:
        i=v.i[first==a]
        if len(i):
            z=symbol(v,p,i,a)
            next_action[i],extra[i]=[h[i,z] for h in pi[a]]
    for i in np.argsort(-extra,kind='stable'):
        b=next_action[i]
        if extra[i]>1.e-12 and cost[b]<=left:
            second[i]=b;left-=cost[b]
    out=execute(v,p,list(zip(first.tolist(),second.tolist())),cost)
    assert out.spend<=cap+1.e-7
    out.q=q;out.price=hi
    return out
