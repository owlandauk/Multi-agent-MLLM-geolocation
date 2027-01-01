"""Sensitivity across pilot samples on the photographer-disjoint development subset."""
from check import *

def study(ds='disjoint',seeds=24):
    b=source(ds)[0]
    tab=tables(ds)
    refs=load(ds)[3]
    results={}
    for seed in range(seeds):
        masks={}
        for frac in [0.,.01,.025,.05]:
            c=components(ds,(frac,seed))
            for mode,w in [('old',reprice(c,np.zeros(2))),('center',policy(ds,c,direction=1,center=True)),
                           ('later',policy(ds,c,direction=1))]:
                masks[frac,mode]=solve(ds,w)
        original=masks[.05,'old']
        h={'plan':tab['old'][original,b.i],'v44':tab['v44'][original,b.i],
           'seven':refs['five'],'eight':refs['eight']}
        h.update({key:tab['new'][m,b.i] for key,m in masks.items()})
        keys=list(h)[1:]
        dif=bootstrap(h,b.group,keys)
        against=dif[:,1:3]
        results.setdefault('v43',[]).append([(against>0).all((1,2)).mean(),0,0,0])
        for j,key in enumerate(keys):
            if key in ['seven','eight']:continue
            gain=h[key]-h['plan']
            results.setdefault(key,[]).append([(against>dif[:,j:j+1]).all((1,2)).mean(),
                                               gain[:,2].sum(),gain[:,4].sum(),gain.sum()])
    for k,row in results.items():
        z=np.array(row)
        print(k,'win count',sum(z[:,0]>.8),'min med max',np.percentile(z[:,0],[0,50,100]).round(4),'avg delta',z[:,1:].mean(0).round(2),flush=True)

if __name__=='__main__':study()
