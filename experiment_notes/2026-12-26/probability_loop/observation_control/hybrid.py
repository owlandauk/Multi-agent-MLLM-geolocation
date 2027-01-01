"""Second factorial analysis and direct component comparisons for the post hoc hybrid."""
from stages import *
from model import channels
from factorial import state,contrasts,product

def policy(b,switches=(1,1,1),discount=.2,mix=.75,feedback=None,light=False):
    sl,dst,plan=switches
    c,(e,s,q)=state(b,sl,dst,plan,controls()['no_echo'],light)
    lv,_=channels(e,'echo',mix)
    s['post']=cond(s['p'],lv)[1]
    def decide(quota):
        mv=take(q,np.ones(len(q),bool),e.tie,quota[0])
        eligible=np.where(mv,b['eligible'][:,1],b['eligible'][:,0])
        r=paid_response(b,mv)
        post=update_stage(e,s,mv,r,'geometry',feedback or c['feedback'])
        score=x_value(post,s['lx'])-discount*signals(e,s,mv,r,post)['novel']
        mx=take(score+2*e.city,eligible,e.tie,quota[1])
        return mv,mx,eligible
    return decide

def run_all(ds,b,light=False):
    from functools import partial
    choose=partial(policy,b,light=light)
    quota=QUOTAS[ds]
    variants={bits:choose(bits) for bits in product((0,1),repeat=3)}
    rt=variants[(1,1,1)](quota)
    if not light:assert all(np.array_equal(a,z) for a,z in zip(rt,staged(b,quota,'fixed','novel')))
    effects=contrasts(ds,b,{bits:hits(b,*fn(quota)).astype(int) for bits,fn in variants.items()})
    alt=dict(hybrid=variants[(1,1,1)],no_SL=variants[(0,1,1)],no_DST=variants[(1,0,1)],
             no_planning=variants[(1,1,0)],no_discount=choose(discount=0),seek=choose(discount=-.2),
             no_echo=choose(mix=0),no_update=choose(feedback='off'),
             no_lookahead=choose((1,1,0),feedback='full'))
    rows=[]
    for k,f in alt.items():
        r=f(quota)
        h=hits(b,*rt)-hits(b,*r)
        z=paired(h,b['group'])
        a=row(ds,b,k,r)
        a.update(hybrid_minus_control=z['macro'],lo=z['macro95'][0],hi=z['macro95'][1],
                 V_swaps=int((rt[0]!=r[0]).sum()//2),X_swaps=int((rt[1]!=r[1]).sum()//2))
        rows.append(a)
    print(ds,[(r['factor'],round(r['pp'],3),r['positive']) for r in effects if '*' not in r['factor']])
    return rows,effects

if __name__=='__main__':
    table,contr=[],[]
    for ds in [DEV]+TEST:
        t,c=run_all(ds,data(ds))
        table+=t
        contr+=c
    output('hybrid.csv',table)
    output('hybrid_contrasts.csv',contr)
