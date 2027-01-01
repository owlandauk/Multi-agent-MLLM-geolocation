"""Development selection, then one replay on previously studied archives."""
from bank import *
from model import (first_record,paid_response,prepare_stage,v_priority,x_priority,update_stage,risk,take,LV,LX)
QUOTAS={'im2gps3k':(2697,1079),'yfcc4k':(4082,2308),'yfcc26k':(19281,12796)}
DEFAULT=dict(model='neutral',channel='geometry',mix=0.,ablation='full',vk='none',xk='none',wv=0.,wx=0.,feedback='full',protect=True)
def config(**kwargs):return dict(DEFAULT,**kwargs)
def start(b,c,tab=None):
    e=first_record(b)
    state=prepare_stage(e,c['model'],c['channel'],c['mix'],c['ablation'],tab)
    q=v_priority(e,state,c['vk'],c['wv'])
    return e,state,q

def run(b,quotas,c,tab=None,cache=None):
    e,state,q=start(b,c,tab) if cache is None else cache
    mv=take(q,np.ones(len(q),bool),e.tie,quotas[0])
    eligible=np.where(mv,b['eligible'][:,1],b['eligible'][:,0])
    response=paid_response(b,mv)
    post=update_stage(e,state,mv,response,c['channel'],c['feedback'])
    score=x_priority(e,state,post,mv,response,c['xk'],c['wx'],c['protect'])
    mx=take(score,eligible,e.tie,quotas[1])
    assert np.all(~mx|eligible) and np.allclose(post.sum(1),1) and np.isfinite(score).all()
    return mv,mx,eligible,post,score

def proper(b,c,tab=None):
    # Evaluate predictions against common targets, even when the action was not selected.
    e,s,q=start(b,c,tab)
    mask=np.ones(len(q),bool)
    post=update_stage(e,s,mask,paid_response(b,mask),c['channel'],c['feedback'])
    t=b['anchor_ring']
    def rps(p):
        return float(((p.cumsum(1)[:,:3]-(t[:,None]<=np.arange(3)))**2).mean())
    result=dict(prior_rps=rps(s['p']),posterior_rps=rps(post))
    for k,j,d,lim in [('V','pv',b['av'],750.),('X','px',b['ax'],2500.)]:
        idx=np.flatnonzero(d<1e5)
        lab=np.searchsorted([200.,lim],d[idx])
        prob=s[j][idx]
        result[k+'_log']=float(-np.log(prob[np.arange(len(idx)),lab]).mean())
        result[k+'_brier']=float(((prob-np.eye(3)[lab])**2).sum(1).mean())
    return result

def result(ds,b,c,name,r=None):
    if r is None:r=run(b,QUOTAS[ds],c)
    d=row(ds,b,name,r)
    d['config']=json.dumps(c,sort_keys=True)
    return d

def dev():
    ds=DEV
    b=data(ds)
    # First select the observation model by proper scoring, without using routing gains.
    table=[]
    for model in ('neutral','uniform','loo','loo_uniform'):
        for ch,values in [('geometry',[0.]),('direct',[.25,.5,.75]),('echo',[.25,.5,.75]),('geocode',[.25,.5,.75])]:
            for mix in values:
                for feedback in ['full','discount','dependent','confidence']:
                    c=config(model=model,channel=ch,mix=mix,feedback=feedback)
                    p=proper(b,c)
                    table.append(dict(model=model,channel=ch,mix=mix,feedback=feedback,**p))
    output('dev_observation.csv',table)
    # Normalise three proper scores by their values under the original fixed channel.
    def key(r):return sum(r[k]/table[0][k] for k in ('V_log','X_log','posterior_rps'))
    best=min(table,key=key)
    chosen=config(**{k:best[k] for k in ('model','channel','mix','feedback')})
    print('fixed',table[0],'chosen',best)
    results=[]
    for key,c in [('previous',config(channel='old')),('fixed',config()),('chosen',chosen)]:
        results.append(result(ds,b,c,key))
    for vk in ('none','seek','avoid','ignorance'):
        for wv in ([0.] if vk=='none' else [.05,.2]):
            base=dict(chosen,vk=vk,wv=wv)
            cache=start(b,base)
            for xk in ('none','seek','avoid','residual','confirm','opposition'):
                for wx in ([0.] if xk=='none' else [.05,.2]):
                    c=dict(base,xk=xk,wx=wx)
                    results.append(result(ds,b,c,'grid',run(b,QUOTAS[ds],c,cache=cache)))
    output('dev_routing.csv',results)
    # Prefer the highest minimum net gain, then mean gain. Ties use the first candidate.
    win=max(results[3:],key=lambda r:(r['min_net'],r['mean_pp']))
    top=json.loads(win['config'])
    for r in results[:3]+[win]:
        print(r['policy'],[r[f'net_{t}'] for t in T],round(r['mean_pp'],4))
    print(top)
    return chosen,top

def manifest():
    return {f:sha(HERE4/f) for f in ['model.py','experiment.py','bank.py','dev_observation.csv','dev_routing.csv']}

if __name__=='__main__':
    chosen,top=dev()
    target=HERE4/'dev_lock.json'
    obj=dict(observation=chosen,policy=top,quotas=QUOTAS,scope='Dev-only selection for this new suite. Historical archive exposure.',hashes=manifest())
    if target.exists():assert json.loads(target.read_text())==json.loads(json.dumps(obj))
    else:put('dev_lock.json',obj)

