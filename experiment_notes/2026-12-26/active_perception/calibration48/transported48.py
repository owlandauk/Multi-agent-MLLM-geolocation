"""Transport only the conditional innovation beyond the expected effect of a second query."""
from witness48 import *
from candidate_stop37 import after_v
from scipy.special import betaincinv

def reliability(ds,w):
    b,p=source(ds)
    # A specific address and a usable response are different. Include token validity.
    active=w.pilot
    z=after_v(b,active)[active]
    n=len(z);k=int((z>=2).sum())
    lo=betaincinv(1+k,1+n-k,.05)
    # Reliability below chance permits abstention from a transported adjustment.
    return max(2*lo-1,0)**2

def transported(ds,w,mode='independent',kind='reliable',direction=1):
    g=reliability(ds,w) if kind=='reliable' else max(2*estimate(ds,w.pilot,'lower')-1,0)**2
    new=adapted(ds,w,mode,'center',.1*g)
    if direction:
        a=3-direction
        new.tables.later[a]=w.tables.later[a]
        new.tables.two[:,a-1]=w.tables.two[:,a-1]
    return new

def screen2(ds):
    b,p=source(ds);w=inputs48(ds);t=evaluation(ds)[0];m=solve(ds,w)
    print(ds,'usable',round(reliability(ds,w),3),'specific',round(max(2*estimate(ds,w.pilot,'lower')-1,0)**2,3))
    for mode in ('solo','clues','independent'):
        for method in ('reliable','specific'):
            c=transported(ds,w,mode,method)
            q=solve(ds,c)
            d=t[q,b.i]-t[m,b.i]
            print(mode,method,sum(q!=m),d.sum(0),d.sum(),flush=True)
if __name__=='__main__':
    for ds in sets:screen2(ds)
