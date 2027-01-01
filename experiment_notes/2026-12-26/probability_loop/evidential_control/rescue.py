"""Second round. Include the option of a 32B coordinate outside the initial region."""
from evaluate import *
from policy import risk

# Conditional V accuracy and 32B reliability can be perturbed in sensitivity checks.
def scores(e,geometry='multi',mode='full',weight=.2,alpha=1.,price=.003):
    p,k,u=belief(e,mode,geometry)
    vl=alpha*V_LIKELIHOOD+(1-alpha)*V_LIKELIHOOD.mean(axis=0)
    xl=alpha*X_LIKELIHOOD+(1-alpha)*X_LIKELIHOOD.mean(axis=0)
    assert np.min(vl)>0 and np.min(xl)>0
    q,after=update(p,vl)
    def x_gain(b):
        prob,post=update(b.ravel(),xl)
        information=(risk(b.ravel())-(prob*risk(post)).sum(1)).reshape(b.shape)
        return information+weight*xl[1,1]*(1-b)
    v_only=risk(p)-(q*risk(after)).sum(1)+.2*p*vl[0,0]
    future=np.maximum(0,x_gain(after)-price)
    future[:,0]=0
    gain=v_only+(q*future).sum(1)-np.maximum(0,x_gain(p)-price)
    if mode=='myopic':gain=v_only
    if mode=='support':gain=p
    if mode=='spread':gain=-np.minimum(e.distance,20040).mean(1)
    if mode=='open_loop':after=np.broadcast_to(p[:,None],after.shape)
    return gain,p,after,x_gain

def rollout(b,v=.9,x=.95,geometry='multi',mode='full',weight=.2,alpha=1.,price=.003,info=None):
    e=evidence(b)
    if info is None:info=scores(e,geometry,mode,weight,alpha,price)
    gain,p,post,x_gain=info
    mv=allocate(gain,e.tie,np.ones(len(p),bool),v)
    eligible=np.where(mv,b['eligible'][:,1],b['eligible'][:,0])
    after=p.copy()
    after[mv]=post[mv,b['obs'][mv]]
    priority=x_gain(after)
    if mode=='support':priority=1-after
    if mode=='spread':priority=-gain
    mx=allocate(priority,e.tie,eligible,x)
    return mv,mx,eligible,after,priority

def study(ds):
    b=load(ds)
    family={}
    rows=[]
    for geo in ('multi','coarse'):
        for mode in ('full','no_sl','no_dst','myopic','open_loop','direct','support','spread','dempster'):
            for w in ([0.,.05,.1,.2,.3] if mode=='full' else [.2]):
                info=scores(evidence(b),geo,mode,w)
                for v in (.8,.85,.9,.95):
                    for x in (.85,.9,.95,.98,1.):
                        name=f'{geo}_{mode}_{w}_{v}_{x}'
                        rt=rollout(b,v,x,geo,mode,w,info=info)
                        if mode=='full' and w==0 and v==.9 and x==.95:
                            old=route(b,plan(evidence(b),geometry=geo),v,x)
                            assert np.array_equal(rt[0],old[0]) and np.array_equal(rt[1],old[1])
                        rows.append(row(ds,b,name,rt))
                        if v==.9 and x==.95 and w==.2:
                            family[name]=rt
    for key in family:
        if '_full_' in key:
            z=next(r for r in rows if r['policy']==key)
            print(ds,key,z['saved_X'],[z['net_'+str(t)] for t in T],round(z['mean_pp'],3),flush=True)
    return rows

if __name__=='__main__':
    dest=HERE/'rescue_lock.json'
    stuff=dict(code=sha(__file__),comparison=sha(HERE/'comparison_lock.json'),
        motivation='Prior stage sometimes omitted X when a distant V correctly signalled a bad anchor.',
        primary='multi_full_0.2_0.9_0.95',alternative='coarse_full_0.2_0.9_0.95',
        caveat='All three splits examined. Second round is retrospective.')
    if sys.argv[1:]==['freeze']:
        with dest.open('x') as out:json.dump(stuff,out,indent=2)
        sys.exit(0)
    assert __debug__ and json.loads(dest.read_text())==stuff
    rows=[]
    for ds in [DEV]+TEST:rows.extend(study(ds))
    write('rescue.csv',rows)

