"""Count-matched alternative prompts. Five returned answers need not cost equal GPU time."""
from specificity53 import *
from five49 import metadata,history,key,center
from preserve49 import cap
from v37_data import access37

def mixed(ds,cols):
    b=source(ds)[0];table=metadata()['complete' if ds=='disjoint' else ds]
    archive=history(ds);a=tuple(cols)
    assert len(set(a))==len(a)==5 and set(a)<=(set(range(7))|set(range(9,14)))
    def field(r,j):
        if j==0:return r['B']
        if j==6:return r['G']
        return r["N"][j-9] if j>=9 else r["C"][j-1]
    obs=[[field(table[t],j) for j in a] for t in b.tie]
    pts=np.array([[r[:2] for r in row] for row in obs],float)
    loc=np.array([[archive.get(key(r),(np.nan,np.nan)) if j<6 else r[:2]
                   for r,j in zip(row,a)] for row in obs],float)
    np.testing.assert_allclose(pts,b.P[:,a],atol=1.e-6,equal_nan=True)
    ok=np.zeros((len(b.i),14),bool)
    ok[:,a]=np.isfinite(pts).all(2)
    lex=access37(ds,b,NS(ok=ok)).places[:,a]
    loc[~ok[:,a]]=np.nan
    medoid=center.__globals__['medoid']
    med=np.array([medoid([tuple(p) for p in row[valid]]) if valid.any() else (np.nan,np.nan)
                  for row,valid in zip(pts,ok[:,a])])
    return NS(pts=pts,geo=lex,loc=loc,med=med,i=b.i)
def check(ds,groups=None):
    ys=load(ds)[3];b=source(ds)[0]
    for cols in groups or [(1,2,3,4,5),(0,1,2,3,4),(1,2,3,4,6),(0,1,2,3,6)]:
        o=mixed(ds,cols)
        if 5 in cols:np.testing.assert_array_equal(hits(ds,o.med),ys['five'])
        q=dict(cap(o))['counts']
        h=hits(ds,q)
        d=bootstrap(dict(plan=h,five=ys['five'],eight=ys['eight']),b.group,['five','eight'],reps=4000)
        print(ds,cols,'-7B',(h-ys['five']).sum(0),'-8B',(h-ys['eight']).sum(0),
              'joint',np.mean((d>0).all((1,2))).round(4),flush=True)
if __name__=='__main__':
    for ds in sets:check(ds)
