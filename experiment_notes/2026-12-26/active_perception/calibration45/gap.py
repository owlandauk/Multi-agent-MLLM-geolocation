"""Measure the actual candidate ceiling on each purchased trajectory."""
from check import *
def report(ds):
    c=policy(ds,components(ds),direction=1,center=True)
    mask=solve(ds,c)
    s=state(ds,mask);x=context45(ds,s)
    tr=relation(ds,s,x);k=choose(s,x,tr)
    same=rank(ds,s,fuse(opinions(s)))[0]
    own=s.q[s.r.i,k]
    gt=load(ds)[0].gt
    hit=(geo(s.q,gt[:,None])[:,:,None]<=RADII).astype(np.int8)
    base=hits(ds,same);new=hits(ds,own)
    oracle=hit.max(1)
    assert (oracle>=new).all() and (oracle>=base).all()
    print(ds,'V45, prior selector, oracle',new.sum(0),base.sum(0),oracle.sum(0),
          '200 hit/possible',int((new-base)[:,2].sum()),int((oracle-base)[:,2].sum()),flush=True)
if __name__=='__main__':
    for ds in sets:report(ds)
