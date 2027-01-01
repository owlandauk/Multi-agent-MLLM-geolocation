"""Fresh pilots for robust value envelopes and unlabelled V observation calibration."""
from robust53 import *

def masks53(ds,seed):
    w=inputs48(ds,seed)
    c=adapted53(ds,seed,'missing')
    np.testing.assert_array_equal(w.pilot,c.pilot)
    r=allocate(ds,mix53(w,c,'pessimistic'))
    r['v52']=allocate(ds,w)['plan']
    r['inv']=allocate(ds,mix53(w,c,'invariant'))['plan']
    r['v51']=route(ds,w,K)['plan']
    b=source(ds)[0];rng=np.random.default_rng(seed+121212)
    n,v=quotas(ds,K)
    a=top(rng.random(len(b.i)),~w.pilot,b,n)
    d=w.pilot|top(rng.random(len(b.i)),~w.pilot,b,v-int(w.pilot.sum()))
    r['random']=a.astype(np.int8)+2*d.astype(np.int8)
    assert all(budget(t)==(n,v) and (t[w.pilot]>=2).all() for t in r.values())
    return r,w.pilot,w.p[2],c.p[2]

def check53(ds,seeds=range(1700,1748)):
    b=source(ds)[0]
    masks={};scores=[]
    for seed in seeds:
        r,pilot,p0,p1=masks53(ds,seed)
        masks[seed]=r
        # Score on the reference controller's nonpilot purchases, with no feedback.
        paid=(r['v52']>=2)&~pilot
        y=np.eye(8)[after_v(b,paid)[paid]]
        err=np.zeros((len(paid),5))
        err[paid,0]=((p0[paid]-y)**2).sum(1)
        err[paid,1]=((p1[paid]-y)**2).sum(1)
        err[paid,2]=(p0[paid,0]-y[:,0])**2
        err[paid,3]=(p1[paid,0]-y[:,0])**2
        err[paid,4]=1.
        scores.append(err)
    g=np.mean(scores,0)
    z=bootstrap({'plan':g,'ref':0*g},b.group,['ref'],reps=8000)[:,0]
    d=(z[:,1]-z[:,0])/z[:,4].clip(1)
    print(ds,'V brier old/new, fallback old/new',np.round(g.sum(0)[:4]/g[:,4].sum(),5),
           'CI',np.percentile(d,[2.5,97.5]).round(5),flush=True)
    validate(ds,seeds,lambda ds,s:masks[s])
if __name__=='__main__':
    assert sha(ARCHIVE.read_bytes())==LOCK
    for ds in sys.argv[1:] or ('im2gps3k','yfcc4k','disjoint','complete'):check53(ds)
