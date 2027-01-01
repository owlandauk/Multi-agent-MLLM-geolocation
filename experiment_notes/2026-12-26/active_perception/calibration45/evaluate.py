"""Exploratory paired results at equal 7B query counts. Never read unpurchased rows to decide."""
from check import *
from cache43 import hit
def summarize(ds):
    b=source(ds)[0];m,p=freeze(ds)
    c=components(ds)
    active=policy(ds,c,direction=1,center=True)
    mask,order=controls42(ds,active)
    mask['fixed']=m
    mask['uncentered']=solve(ds,policy(ds,c,direction=1))
    # With no observation dependence the centered correction cancels identically.
    np.testing.assert_array_equal(m,solve(ds,policy(ds,c,direction=1,center=True,feedback=False)))
    for k,t in mask.items():assert budget(t)==budget(m)==CAP[ds]
    # Build policy paths first. Evaluation can then select entries from per-mask tables.
    tab=tables(ds,full=True)
    np.testing.assert_array_equal(tab['old'][m,b.i],hits(ds,p))
    h={k:tab['new'][t,b.i] for k,t in mask.items()}
    for k,t in tab.items():
        if k not in ('old','v44','new'):h[k]=t[mask['plan'],b.i]
    h['v44']=tab['v44'][m,b.i];h['v43']=tab['old'][m,b.i]
    h['abs']=tab['v44'][mask['plan'],b.i]
    refs=load(ds)[3];h.update(seven=refs['five'],eight=refs['eight'])
    keys=['seven','eight','v43','v44','fixed','myopic','one_adv','simple','uncentered','noCorr','noSL','noDST','abs','far']
    draws=bootstrap(h,b.group,keys,reps=40000 if ds=='disjoint' else 4000)
    print(ds,'budget',budget(m),'both',sum(mask['plan']==3),'rerouted',sum(mask['plan']!=m),
          'plan',h['plan'].sum(0),'fixed',h['fixed'].sum(0),flush=True)
    print('joint plan',np.mean((draws[:,:2]>0).all((1,2))),
          '200 fixes vs V44',np.sum(h['plan'][:,2]>h['v44'][:,2]),'harm',np.sum(h['plan'][:,2]<h['v44'][:,2]),flush=True)
    for j,k in enumerate(keys[2:],2):
        delta=h['plan']-h[k]
        print(k,'delta',delta.sum(0),'200 CI',np.percentile(draws[:,j,2],[2.5,97.5]).round(2),
              'sum CI',np.percentile(draws[:,j].sum(1),[2.5,97.5]).round(1),'joint',
              round(np.mean((draws[:,:2]>draws[:,j:j+1]).all((1,2))),5),flush=True)

if __name__=='__main__':
    assert sha(ARCHIVE.read_bytes())==LOCK
    for ds in ('disjoint','im2gps3k','yfcc4k','complete'):summarize(ds)
