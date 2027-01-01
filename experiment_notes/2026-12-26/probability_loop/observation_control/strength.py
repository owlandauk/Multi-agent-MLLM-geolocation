"""Separate regularisation of repeated draws and a single geocode, under hybrid routing."""
from hybrid import *

from factorial import belief_pair

def test_strength(ds,b):
    e=first_record(b)
    lv,lx=channels(e,'geometry',0.)
    echo=channels(e,'echo',.75)[0]
    def solve(wc,wg):
        p,u=belief_pair(e,wc,wg)
        pv,post=cond(p,lv)
        cont=np.maximum(0,x_value(post,lx[:,None,:,:])-.003)
        cont[:,0]=0
        q=risk(p)-(pv*risk(post)).sum(1)+.2*p[:,0]*lv[:,0,0]
        q=q+(pv*cont).sum(1)-np.maximum(0,x_value(p,lx)-.003)+.2*u.mean(1)
        mv=take(q,np.ones(len(q),bool),e.tie,QUOTAS[ds][0])
        eligible=np.where(mv,b['eligible'][:,1],b['eligible'][:,0])
        resp=paid_response(b,mv)
        s=dict(p=p,post=cond(p,echo)[1],u=u,px=cond(p,lx)[0])
        after=update_stage(e,s,mv,resp,'geometry')
        score=x_value(after,lx)-.2*signals(e,s,mv,resp,after)['novel']
        mx=take(score+2*e.city,eligible,e.tie,QUOTAS[ds][1])
        return mv,mx,eligible
    ref=policy(b,(0,1,1))(QUOTAS[ds])
    full=policy(b)(QUOTAS[ds])
    rows=[]
    for wc,wg in product((0.,.5,1.,2.),repeat=2):
        r=solve(wc,wg)
        if wc==wg and wc in (0.,2.):
            assert all(np.array_equal(a,z) for a,z in zip(r,ref if wc==0. else full))
        item=row(ds,b,f'C{wc}_G{wg}',r)
        z=paired(hits(b,*r)-hits(b,*ref),b['group'])
        item.update(vs_unregularized=z['macro'],lo=z['macro95'][0],hi=z['macro95'][1])
        rows.append(item)
    return rows

if __name__=='__main__':
    rows=[test_strength(ds,data(ds)) for ds in [DEV]+TEST]
    output('strength.csv',sum(rows,[]))
    for group in zip(*rows):
        print(group[0]['policy'],*[round(t['vs_unregularized'],3) for t in group])
