"""Paired validation on the same archives. Exploratory, without model fitting."""
from branches import *

def regional_plans(ds,b):
    f=evidence_bank(ds)
    cs=components(ds,b,names(ds,b))
    mask=rules(f)['balanced']
    t=corrected_bank(b,mask)
    ps={k:propose(ds,b,f,cs,k,'unresolved','old') for k in cs}
    z=ps[1,1,1]
    plans=dict(main=z,old=cs[1,1,1],terminal_only=cs[1,1,1],routing_only=z,
               no_SL=ps[0,1,1],no_DST=ps[1,0,1],myopic=ps[1,1,0],
               feasible=propose(ds,b,f,cs,(1,1,1),'unresolved','feasible'),
               simple=ps[0,0,0])
    banks=dict(old=b,routing_only=b)
    return t,ps,plans,banks

def assess(ds):
    b=data(ds)
    t,ps,plans,banks=regional_plans(ds,b)
    core={k:hits(t,*v[-1]).astype(int) for k,v in ps.items()}
    coefs=contrasts(ds,b,core)
    main=core[1,1,1]
    stats={}
    for k,p in plans.items():
        v,x,el=p[-1]
        assert (v.sum(),x.sum())==QUOTAS[ds] and not (x&~el).any()
        tb=banks.get(k,t)
        alt=hits(tb,v,x)
        delta=main-alt
        stats[k]=dict(**summary(ds,tb,p[-1]),vs_main=paired(delta,b['group']),
           fixes=(delta>0).sum(0).tolist(),losses=(delta<0).sum(0).tolist(),
           V_swaps=int((plans['main'][-1][0]!=v).sum()//2),X_swaps=int((plans['main'][-1][1]!=x).sum()//2))
    budgets=[]
    for dv,dx in product((.98,1.,1.02),repeat=2):
        nv,nx=QUOTAS[ds]
        row={}
        for k,(q,x0,x1,_) in plans.items():
            v=take(q,np.ones(len(q),bool),b['tie'],round(nv*dv))
            el=np.where(v,b['eligible'][:,1],b['eligible'][:,0])
            x=take(np.where(v,x1,x0),el,b['tie'],round(nx*dx))
            row[k]=(hits(banks.get(k,t),v,x)-b['ref']).sum(0).tolist()
        budgets.append(row)
    boot=resample(ds,t,{k:plans[k] for k in ('main','old','terminal_only','no_SL','myopic','simple')},
        reps=3000,seed=9117123,banks=banks)
    print(ds,{k:round(z['all5'],4) for k,z in boot.items() if isinstance(z,dict)},flush=True)
    return dict(observed=stats,bootstrap=boot,contrasts=coefs,quotas=budgets,
        subsets={k[5:]:paired((main-b['ref'])[mask],b['group'][mask]) for k,mask in b.items() if k.startswith('mask_')})
if __name__=='__main__':
    out={}
    for ds in [DEV]+TEST:
        out[ds]=assess(ds)
        save('regional_check.json',out)
