"""Paired counterfactual routing. Allocate V and X independently at the incumbent counts."""
from trial import *
from model import x_value
from factorial import state

def old_info(b,sl=1,dst=1,plan=1,discount=.2):
    e,s,q=state(b,sl,dst,plan,controls()['no_echo'])[1]
    lv,_=channels(e,'echo',.75)
    s['post']=cond(s['p'],lv)[1]
    def score(mv):
        r=paid_response(b,mv)
        post=update_stage(e,s,mv,r,'geometry','full' if plan else 'off')
        return x_value(post,s['lx'])-discount*signals(e,s,mv,r,post)['novel']+2*e.city
    return q,score(np.zeros_like(q,bool)),score(np.ones_like(q,bool))

def schedule_scores(ds,b,q,x0,x1):
    v=take(q,np.ones(len(q),bool),b['tie'],QUOTAS[ds][0])
    el=np.where(v,b['eligible'][:,1],b['eligible'][:,0])
    x=take(np.where(v,x1,x0),el,b['tie'],QUOTAS[ds][1])
    return q,x0,x1,(v,x,el)

def options(ds,b):
    old=old_info(b)
    origin=schedule_scores(ds,b,*old)
    assert all(np.array_equal(a,z) for a,z in zip(staged(b,QUOTAS[ds],'fixed','novel'),origin[3]))
    yield 'hybrid',origin
    for name,c in [('floor',BASELINE),('joint',Joint(echo=0.)),('light',replace(BASELINE,strength=.5)),
                   ('soft',replace(BASELINE,harm=.5)),('noharm',replace(BASELINE,harm=0.))]:
        f=trial if isinstance(c,Joint) else simulate
        new=f(ds,b,c,None,True)
        yield name,new
        yield name+'_V',schedule_scores(ds,b,new[0],*old[1:])
        yield name+'_X',schedule_scores(ds,b,old[0],*new[1:3])
        # Average policies in their native utility units.
        # Neither future eligibility nor any V outcomes enter this ranking.
        yield name+'_mix',schedule_scores(ds,b,.5*new[0]+.5*old[0],new[1]+old[1],new[2]+old[2])

if __name__=='__main__':
    rows=[]
    for ds in [DEV]+TEST:
        b=data(ds)
        for k,r in options(ds,b):
            s=summary(ds,b,r[-1])
            rows.append(dict(ds=ds,policy=k,pp=s['pp'],**{str(t):x for t,x in zip(T,s['net'])}))
    dump_csv('allocation.csv',rows)
    for k in dict.fromkeys(r['policy'] for r in rows):
        print(k,*[(r['pp'],min(r[str(t)] for t in T)) for r in rows if r['policy']==k])
