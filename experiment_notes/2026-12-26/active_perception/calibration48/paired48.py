"""Cross-seed replication, same paid terminal and pilot for every controller."""
from transported48 import *
from candidate_stop37 import cost
def arms(ds,w):
    b,p=source(ds)
    masks=controls42(ds,w)[0]
    return {k:masks[k] for k in ('plan','one_adv','myopic','tight','simple')}

def collect(ds,seed):
    baseline=inputs48(ds,seed)
    w=transported(ds,baseline)
    m=arms(ds,w)
    m['v47']=solve(ds,baseline)
    m['static']=static(ds,w)
    # Blind continuation observes no N symbol when ranking the V purchase.
    flat={a:np.broadcast_to((w.tables.later[a]*w.p[a]).sum(1,keepdims=True),w.tables.later[a].shape) for a in (1,2)}
    two=w.tables.one+np.column_stack([np.maximum(0,flat[a][:,0]) for a in (1,2)])-np.maximum(w.tables.one[:,::-1],0)
    blind=NS(**(vars(w)|dict(tables=NS(one=w.tables.one,two=two,later=flat))))
    m['blind']=solve(ds,blind)
    # Conditional second step retained; first stage does not account for its option.
    committed=np.stack([lower(w.first[a]+w.tables.later[a],w.p[a],.1) for a in (1,2)],1)
    two=np.maximum(w.tables.one,committed)-np.maximum(w.tables.one[:,::-1],0)
    nooption=NS(**(vars(w)|dict(tables=NS(one=w.tables.one,two=two,later=w.tables.later))))
    m['nooption']=solve(ds,nooption)
    assert all(budget(t)==CAP[ds] for t in m.values())
    assert all((m[key][w.pilot]>=2).all() for key in m if key not in ('simple','tight'))
    return m

def quantify(ds,method=collect,seeds=range(800,848)):
    b,p=source(ds);t,_,oracle=evaluation(ds)
    inputs=[method(ds,seed) for seed in seeds]
    rows=[{k:t[m,b.i] for k,m in z.items()} for z in inputs]
    keys=list(rows[0]);y=shared_rates(ds,rows,keys,30000 if ds=='disjoint' else 4000)
    print(ds,'cap',CAP[ds],cost(inputs[0]['plan']),'joint',np.percentile(y[:,0],[0,50,100]).round(5),'over80',(y[:,0]>.8).sum(),
          'oracle gap',np.mean([(oracle[z['plan'],b.i]-r['plan']).sum(0) for z,r in zip(inputs,rows)],0).round(2),flush=True)
    for j,key in enumerate(keys[1:],1):
        diff=np.stack([r['plan']-r[key] for r in rows])
        d=diff.mean(0)
        ci=bootstrap({'plan':d,'zero':d*0},b.group,['zero'],reps=4000)[:,0] if d.any() else np.zeros((1,5))
        print(key,'over80',(y[:,j]>.8).sum(),'W/T/L',[int((np.sign(diff.sum((1,2)))==i).sum()) for i in [1,0,-1]],
              'net',d.sum(0).round(2),'95% total',np.percentile(ci.sum(1),[2.5,97.5]).round(1),
              '200',np.percentile(ci[:,2],[2.5,97.5]).round(1),flush=True)
if __name__=='__main__':
    for ds in sys.argv[1:] or sets:quantify(ds)
