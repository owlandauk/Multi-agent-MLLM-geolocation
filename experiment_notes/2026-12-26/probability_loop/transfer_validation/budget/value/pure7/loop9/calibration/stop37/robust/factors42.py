"""Disable online SL/DST separately, leaving the historical world fixed."""
from final42 import *
from v37_data import lookup15,access37,points37
def factors(ds):
    b=source(ds)[0]
    off=np.zeros_like(b.i,bool)
    points=points37(b,lookup15(ds,b),access37(ds,b,visible(b,off,off)).places)
    chosen={}
    with np.load(F37/ds/'arms.npz') as z:
        for tag in ['11','01','10','00','C11']:
            c=candidate(ds,sl=tag[0]!='0',dst=tag[1]!='0')
            a,o=allocate(ds,c)
            m=a['plan']
            t=z['t'+tag+('' if tag=='C11' else '1')]
            old=points[b.i,t[0]]
            new=points[b.i,t[m,b.i]]
            shift=geo(old,new)
            change=evidence(b,m,old,new).mean(1)
            use=np.where((shift>25)&(shift<=2500)&(change<-.25),0,m)
            chosen[tag]=t[use,b.i]
            if tag=='11':
                assert np.array_equal(use,retain(ds,m,.25))
    truth=load(ds)[0]
    y={k:truth.hit[b.i,v] for k,v in chosen.items()}
    print(ds,{k:(y['11']-v).sum().item() for k,v in y.items()},flush=True)
def variability():
    ds='disjoint'
    b=source(ds)[0]
    p=[]
    for seed in range(12):
        _,used,_=outputs(ds,candidate(ds,seed))
        y=score(ds,used)
        z=bootstrap(y,b.group,['five','eight'])
        p.append((z>0).all((1,2)).mean())
    print('joint across pilots',np.round([min(p),np.median(p),max(p)],4))
if __name__=='__main__':
    for ds in sets:factors(ds)
    variability()
