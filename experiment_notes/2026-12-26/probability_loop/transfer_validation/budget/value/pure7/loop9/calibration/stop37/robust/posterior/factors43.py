"""Disable online SL/DST separately, leaving the historical world fixed."""
from final43 import *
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
            r=inputs43(ds,m,use)
            r.p=points[b.i,t[use,b.i]]
            chosen[tag]=decide(r)
            if tag=='11':
                assert np.array_equal(use,retain(ds,m,.25))
    y={k:hits(ds,v) for k,v in chosen.items()}
    print(ds,{k:(y['11']-v).sum().item() for k,v in y.items()},flush=True)

if __name__=='__main__':
    for ds in sets:factors(ds)
    y=assess('disjoint',candidate,reps=40000)
    b=source('disjoint')[0]
    z=bootstrap(y,b.group,['v42','myopic','one_adv','simple','tight'],reps=40000)
    print('net 95%',np.percentile(z.sum(2),[2.5,97.5],axis=0),'200 vs v42',np.percentile(z[:,0,2],[2.5,97.5]))
