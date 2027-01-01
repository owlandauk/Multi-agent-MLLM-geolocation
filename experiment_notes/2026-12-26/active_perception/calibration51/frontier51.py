"""Fixed-controller intervention on the N and V quotas. Eval has no feedback to routing."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'calibration50'))
from decoder50 import *
from candidate_stop37 import event_n,cost
from check import sha,ARCHIVE,LOCK
# Percent of original V43 per-channel quota. Hold each channel fixed in turn.
GRID=((100,100),(100,90),(100,75),(100,50),(100,25),(75,100),(50,100),(75,75),(50,50))
def quotas(ds,k):
    return tuple(round(n*p/100) for n,p in zip(CAP[ds],k))
def top(a,ok,b,count):
    assert 0<=count<=ok.sum()
    return take(a,ok,b.tie,count).astype(bool) if count else np.zeros(len(ok),bool)
def budget(m):
    return int(np.count_nonzero(m&1)),int(np.count_nonzero(m&2))

def program(ds,w,score,cap,feedback=True):
    b=source(ds)[0];first=w.pilot
    n=top(score,~first,b,cap[0])
    rank=w.tables.one[:,1].copy()
    i=b.i[n]
    # The V pilot is mandatory. N is acquired before the remaining V votes.
    if feedback:
        z=event_n(b,n)[n]
        rank[n]=w.tables.later[1][i,z]
    v=first|top(rank,~first,b,cap[1]-int(first.sum()))
    m=n.astype(np.int8)+2*v.astype(np.int8)
    assert budget(m)==cap and np.all(m[first]>=2)
    return m

def route(ds,w,k):
    cap=quotas(ds,k);n,v=w.tables.one.T
    out={key:program(ds,w,score,cap) for key,score in
         [('plan',w.tables.two[:,0]),('myopic',n),('adv',n-np.maximum(v,0))]}
    out['static']=program(ds,w,n,cap,False)
    return out

def study(ds,seeds=range(1200,1248),grid=GRID):
    b=source(ds)[0];history=[]
    for seed in seeds:
        w=inputs48(ds,seed)
        history.append({k:route(ds,w,k) for k in grid})
    t,_,_=table50(ds);prior=evaluation(ds)[0]
    rows=[]
    for entry in history:
        row={'plan':t[entry[grid[0]]['plan'],b.i]}
        for k,r in entry.items():
            row[k]=t[r['plan'],b.i]
            row['v47',k]=prior[r['plan'],b.i]
        rows.append(row)
    keys=[key for k in grid for key in [k,('v47',k)]]
    freq=shared_rates(ds,rows,keys,30000 if ds=='disjoint' else 4000)
    print(ds,'V50/V47, strict >80 pass; same first-stage procedure throughout',flush=True)
    for j,k in enumerate(grid):
        masks=[row[k] for row in history]
        sec=cost(masks[0]['plan'])
        shift=np.mean([(r[k]-r['plan']).sum(0) for r in rows],0)
        dif=np.array([[(t[m['plan'],b.i]-t[m[a],b.i]).sum(0) for a in ('myopic','adv','static')] for m in masks])
        print(ds,k,'sec',round(sec,3),'pass',(freq[:,2*j:2*j+2]>.8).sum(0),'median',
              np.median(freq[:,2*j:2*j+2],axis=0).round(4),'shift',shift.round(1),
              'vs m/a/s',dif.sum(2).mean(0).round(1),'wins',(dif.sum(2)>0).sum(0),flush=True)

if __name__=='__main__':
    assert sha(ARCHIVE.read_bytes())==LOCK
    for ds in sys.argv[1:] or ('disjoint','im2gps3k','yfcc4k','complete'):study(ds)
