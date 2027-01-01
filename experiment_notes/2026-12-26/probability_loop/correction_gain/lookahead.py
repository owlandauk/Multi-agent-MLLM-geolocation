"""Final retrospective comparison with Bayesian feedback disabled, observable veto retained."""
from confirm import *
from sequential_gain import LOOKAHEAD

def contrast(ds):
    b=data(ds)
    nm=names(ds,b)
    cases=dict(previous=PREV,lookahead=LOOKAHEAD,reactive=replace(LOOKAHEAD,lookahead=False),
               no_SL=replace(LOOKAHEAD,sl=False),no_DST=replace(LOOKAHEAD,dst=False),
               no_guard=replace(LOOKAHEAD,protect='off'),no_names=replace(LOOKAHEAD,adjustment=0.),
               fixed_SL=replace(LOOKAHEAD,regularization=1.),feedback=MAIN)
    plans={k:info(ds,b,nm,v) for k,v in cases.items()}
    core=hits(b,*plans['lookahead'][-1])
    changes={}
    for k,item in plans.items():
        h=hits(b,*item[-1])
        diff=core-h
        changes[k]=dict(**summary(ds,b,item[-1]),vs_control=round(pp(diff),6),corrected=(diff>0).sum(0).tolist(),
                        lost=(diff<0).sum(0).tolist(),ci=paired(diff,b['group'])['macro95'])
    fact={}
    for sl,dst,plan in product((0,1),repeat=3):
        r=info(ds,b,nm,replace(LOOKAHEAD,sl=sl,dst=dst,lookahead=plan))[-1]
        fact[sl,dst,plan]=hits(b,*r).astype(int)
    effects=contrasts(ds,b,fact)
    assert np.array_equal(core,fact[1,1,1])
    counts=[]
    for dv,dx in product((.98,1.,1.02),repeat=2):
        nv,nx=QUOTAS[ds]
        pair={}
        for k in ('lookahead','previous','reactive','no_SL'):
            q,off,on,_=plans[k]
            v=take(q,np.ones(len(q),bool),b['tie'],round(nv*dv))
            el=np.where(v,b['eligible'][:,1],b['eligible'][:,0])
            x=take(np.where(v,on,off),el,b['tie'],round(nx*dx))
            pair[k]=(hits(b,v,x)-b['ref']).sum(0).tolist()
        counts.append(pair)
    print(ds,[(k,changes[k]['vs_control']) for k in ('previous','reactive','no_SL','no_DST','fixed_SL')],flush=True)
    boot=resample(ds,b,dict(previous=plans['previous'],main=plans['lookahead'],reactive=plans['reactive'],no_SL=plans['no_SL']))
    print(ds,[(k,round(v['all5'],4)) for k,v in boot.items() if isinstance(v,dict)],flush=True)
    return dict(observed=changes,bootstrap=boot,quotas=counts,contrasts=effects,
                subsets={k[5:]:(core-b['ref'])[mask].sum(0).tolist() for k,mask in b.items() if k.startswith('mask_')})
if __name__=='__main__':
    out={}
    for ds in ['yfcc4k',DEV,'yfcc26k']:
        out[ds]=contrast(ds)
        save('lookahead.json',out)
