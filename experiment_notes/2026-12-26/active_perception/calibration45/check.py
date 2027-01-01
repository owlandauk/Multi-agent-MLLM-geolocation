"""Fixed-mask paired comparisons. Proxy witnesses and labels never enter the same stage."""
from relative import *
from lookahead45 import policy

def choose(s,x,tr,sl=True,dst=True):
    sig=signals(s,x,combine(tr,sl,dst))
    far=selection(s,x,sig,'shared','far',1,.30)
    mid=selection(s,x,sig,'orphan','mid',5,.30)
    return np.where(far>0,far,mid)

def decisions(ds,m,full=False):
    s=state(ds,m);x=context45(ds,s);tr=relation(ds,s,x)
    k=choose(s,x,tr)
    poses={'new':s.q[s.r.i,k],'old':s.old,'v44':rank(ds,s,fuse(opinions(s)))[0]}
    if full:
        for key,j in [('noSL',choose(s,x,tr,False)),('noDST',choose(s,x,tr,True,False)),
                      ('noCorr',choose(s,x,relation(ds,s,x,False)))]:
            poses[key]=s.q[s.r.i,j]
        poses['far']=s.q[s.r.i,selection(s,x,signals(s,x,combine(tr)),'shared','far',1,.30)]
    return poses

def tables(ds,full=False):
    b=source(ds)[0]
    ys=[]
    for a in range(4):
        # Offline evaluator tabulates counterfactuals. A routed row can index
        # only its own paid branch; routing is computed in a separate function.
        pos=decisions(ds,np.full(len(b.i),a),full)
        ys.append({k:hits(ds,q) for k,q in pos.items()})
    return {k:np.stack([t[k] for t in ys]) for k in ys[0]}

def solve(ds,c):
    b,pos=source(ds)
    m,o=replay(b,pos,c,PRICES,CAP[ds],chunk=256)
    assert budget(m)==CAP[ds] and np.all((o&m)==o)
    return m

def main(ds):
    b=source(ds)[0]
    m,p=freeze(ds)
    masks={}
    for frac in [0,.01,.025,.05]:
        c=components(ds,(frac,None))
        for mode,w in [('old',reprice(c,np.zeros(2))),('center',policy(ds,c,direction=1,center=True)),
                       ('later',policy(ds,c,direction=1)),('neutral',policy(ds,c,scale=.025,penalty=1.,direction=1))]:
            masks[frac,mode]=solve(ds,w)
    np.testing.assert_array_equal(m,masks[.05,'old'])
    tab=tables(ds)
    prior=hits(ds,p);np.testing.assert_array_equal(prior,tab['old'][m,b.i])
    def delta(m):return tab['new'][m,b.i]-prior
    print(ds,'v44-v43',(tab['v44'][m,b.i]-prior).sum(0),'fixed',delta(m).sum(0),flush=True)
    return {k:delta(t).sum(0) for k,t in masks.items()}

if __name__=='__main__':
    data=[main(ds) for ds in sets]
    for k in data[0]:
        z=np.stack([r[k] for r in data])
        print(k,z[:,0],z[:,1],z[:,2],z[:,3:].sum(1),z.sum(1),z[3])
