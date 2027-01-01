"""Conservative correction-value priors. Keep the same two action caps."""
from confirm import *
from stability43 import scoring_table

def signals(ds):
    b=source(ds)[0]
    s=state(ds,np.zeros(len(b.i),int))
    y=fuse(opinions(s))
    pr=project(ds,y)[:,0]
    # Avoid buying another prompt with little specific evidence. Distinguish
    # ignorance from a disagreement among two plausible hypotheses.
    vac=(y.ignorance[:,0]-y.conflict[:,0]).mean(1)
    fragile=(1-pr[:,4])*(1-pr[:,2])
    ambiguous=4*pr[:,2]*(1-pr[:,2])
    precise=pr[:,1]-pr[:,0]
    common=freq(ds,s.old);bias=common/(.003+common)
    return dict(ignorance=(-vac,0),broad=(-fragile,0),anchored=(-fragile,precise*(1-bias)),
                evidence=(ambiguous*(1-vac),0),distinct=(0,precise*(1-bias)),
                repeated=(-bias*(1-pr[:,2]),0),unresolved=(-y.conflict[:,0,2],0))

def check(ds):
    b,pos=source(ds)
    old,p=freeze(ds);base=hits(ds,p)
    c=components(ds)
    f=signals(ds)
    rows={};table=scoring_table(ds)
    np.testing.assert_array_equal(table[old,b.i],base)
    for key,v in f.items():
        for weight in (.005,.015):
            q=change(c,v,weight)
            m,o=replay(b,pos,q,PRICES,CAP[ds],chunk=256)
            assert budget(m)==CAP[ds]==budget(old)
            rows[key,weight]=(table[m,b.i]-base).sum(0)
    return rows

if __name__=='__main__':
    data=[check(ds) for ds in sets]
    for k in data[0]:
        z=np.stack([r[k] for r in data])
        print(k,z.sum(1),z[:,2],z[3])
