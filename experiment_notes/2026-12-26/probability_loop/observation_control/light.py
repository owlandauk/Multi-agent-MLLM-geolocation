"""One unit of prior weight on G, none on the direct family."""
from hybrid import *
from validate import reallocate

def resample_light(ds,b):
    e,s,q=state(b,1,1,1,controls()['no_echo'],True)[1]
    lv,_=channels(e,'echo',.75)
    s['post']=cond(s['p'],lv)[1]
    def score(mv):
        r=paid_response(b,mv)
        post=update_stage(e,s,mv,r,'geometry')
        return x_value(post,s['lx'])-.2*signals(e,s,mv,r,post)['novel']+2*e.city
    rt=policy(b,light=True)(QUOTAS[ds])
    return reallocate(ds,b,custom={'light':(q,score(np.zeros_like(q,bool)),score(np.ones_like(q,bool)),rt)})

if __name__=='__main__':
    table,effects,stats=[],[],{}
    with open(HERE4/'strength.csv') as f:
        target={r['dataset']:r for r in csv.DictReader(f) if r['policy']=='C0.0_G1.0'}
    for ds in [DEV]+TEST:
        b=data(ds)
        rows,c=run_all(ds,b,True)
        assert all(str(rows[0]['net_'+str(t)])==target[ds]['net_'+str(t)] for t in T)
        rows[0]['policy']='light'
        table+=rows
        effects+=c
        stats[ds]=resample_light(ds,b)
        print(ds,stats[ds]['light']['all5'],flush=True)
    output('light.csv',table)
    output('light_contrasts.csv',effects)
    put('light_validation.json',stats)
