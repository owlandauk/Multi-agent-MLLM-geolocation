"""Decompose lookahead into a fixed bundle and the option of acting on a reply."""
from switches50 import *
def decompose(ds,w):
    n,v=w.tables.one.T
    z=w.tables.later[1];h=w.first[1];p=w.p[1]
    direct=n-np.maximum(v,0)
    fixed=np.maximum(n,lower(h+z,p,.1))-np.maximum(v,0)
    adaptive=w.tables.two[:,0]
    assert (adaptive>=fixed-1e-10).all() and (fixed>=direct-1e-10).all()
    # With a positive shadow price, compute value of flexibility under exactly
    # the same continuation payoff and baseline opportunity cost.
    cap=CAP[ds][1]-w.pilot.sum()
    price=np.partition(v[~w.pilot],-cap)[-cap]
    fixed2=np.maximum(n,lower(h+z-price,p,.1))-np.maximum(v-price,0)
    adaptive2=lower(h+np.maximum(0,z-price),p,.1)-np.maximum(v-price,0)
    return dict(plan=adaptive,commit=fixed,adv=direct,price=adaptive2,fixedprice=fixed2)

def run(ds,seeds=range(1100,1148)):
    b=source(ds)[0];t=table50(ds)[0]
    rows=[];stats=[]
    for seed in seeds:
        w=inputs48(ds,seed);z=w.tables.later[1];h=w.first[1];p=w.p[1]
        q=decompose(ds,w)
        m={k:control(ds,w,r,z) for k,r in q.items()}
        n=m['plan']%2==1
        obs=event_n(b,n)[n]
        # Hold first queries fixed and rank follow-ups without looking at the reply.
        blind=(p*z).sum(1,keepdims=True)
        m['blind']=control(ds,w,q['plan'],np.broadcast_to(blind,z.shape))
        # Estimate real second-stage cutoff after purchasing N; used only for diagnostics.
        active=(m['plan']>=2)&~w.pilot
        score=w.tables.one[:,1].copy();score[n]=z[b.i[n],obs]
        price=score[active].min()
        possible=(p*(z>price)).sum(1)
        options=n&(possible>.05)&(possible<.95)
        den=(q['plan']-q['adv'])[n].sum()
        num=(q['plan']-q['commit'])[n].sum()
        stats.append([sum(n),options.sum(),(m['plan']!=m['commit']).sum(),(m['plan']!=m['blind']).sum(),num/den])
        rows.append({k:t[a,b.i] for k,a in m.items()})
    print(ds,'N, uncertain V, changed commit, blind, fraction option',np.mean(stats,0).round(4),flush=True)
    for a,c in [('plan','commit'),('commit','adv'),('plan','adv'),('plan','blind'),('price','fixedprice')]:
        dd=np.stack([r[a]-r[c] for r in rows])
        d=dd.mean(0)
        ci=bootstrap({'plan':d,'ref':d*0},b.group,['ref'],reps=8000)[:,0] if d.any() else np.zeros((1,5))
        print(a,c,'WTL',[int((np.sign(dd.sum((1,2)))==i).sum()) for i in [1,0,-1]],
              'net',d.sum(0).round(2),'CI',np.percentile(ci.sum(1),[2.5,97.5]).round(2),
              '200',np.percentile(ci[:,2],[2.5,97.5]).round(2),flush=True)
if __name__=='__main__':
    for ds in ('im2gps3k','yfcc4k','disjoint','complete'):run(ds)
