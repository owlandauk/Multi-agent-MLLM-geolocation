"""Precompute offline response tables. Ground truth is reserved for scoring."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from evaluate_transfer import *
from dispatch import CITY_LEVEL,STREETS
CACHE=Path('/private/tmp/geo_pomdp_budget')
def make(ds,small):
    key,b,t,r,f=split(ds,small)
    q,x0,x1,(v,x,el)=r
    z=banks(ds,b,t,f)['all']
    src={r['id']:r for r in archive().data[ds]['rows']}
    rows=[src[ident] for ident in b['ids']]
    cs=[[row['B'],row['G'],row['V'],row['X'],*row['C'],*row['N']] for row in rows]
    labels=np.array([[(haversine(*xy(pt),*row['gt']) if xy(pt) else np.inf)<=T for pt in pts] for row,pts in zip(rows,cs)],np.int8)
    pos=np.array([[xy(pt) or (np.nan,np.nan) for pt in pts] for pts in cs])
    lat,lon=np.radians(pos.T).transpose(0,2,1)
    def gap(a): return np.sin((a[:,:,None]-a[:,None,:])*.5)**2
    D=12742*np.arcsin(np.sqrt(np.clip(gap(lat)+np.cos(lat)[:,:,None]*np.cos(lat)[:,None,:]*gap(lon),0,1)))
    D[~np.isfinite(D)]=1e6
    idx=z['idx'].copy()
    a=np.asarray(C)[b['anchor_col']]
    assert np.array_equal(labels[np.arange(len(v)),a],b['a_hit'])
    assert np.array_equal(labels[:,3],b['x_hit'])
    for j in range(4):
        ok=b['eligible'][:,j//2] if j%2 else np.ones(len(v),bool)
        assert np.array_equal(labels[np.arange(len(v)),idx[:,j]][ok],z['hit'][:,j][ok])
    np.savez(CACHE/key,D=D,labels=labels,ref=b['ref'],q=q,x0=x0,x1=x1,eligible=b['eligible'],a=a,
          idx=idx,city=b['city'],vn=b['v_city'],street=b['v_street'],nm=b['refn'],con=f['con'],
          v=v,x=x,tie=b['tie'],group=b['group'],refx=b['refx'])
    print(key,len(x),sum(x),sum(el),flush=True)
if __name__=='__main__':
    CACHE.mkdir(exist_ok=True,mode=0o700)
    verify()
    for ds,small in SPLITS:make(ds,small)
