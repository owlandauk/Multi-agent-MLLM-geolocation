"""Diagnostic upper bounds only. Score only the already acquired branches."""
from locked36 import *
def headroom36(ds):
    src=cohort7(ds)
    b=scoring(ds)
    with np.load(F35/ds/'arms.npz') as z:
        assert str(z['model'])==ver35()
        m=routes(src,z['q111'],z['n111'])
        k=z['t111'][m,b.i]
        full=b.hit[b.i,k]
        raw=np.where(k>=14,k-14,k)
    s=visible(src,m>=2,m%2==1)
    valid=layers(s)[4]
    paid=(b.hit[:,:14,:]*valid[:,:,None]).max(1)
    print(ds,len(b.i),'miss', (1-full).sum(0),'recoverable',((1-full)*paid).sum(0))
    for j in (2,4):
        # Existence of an alternative without damaging any other hit.
        preserve=(b.hit[:,:14,:]>=full[:,None]).all(2)
        acceptable=valid&preserve&(b.hit[:,:14,j]>0)
        feasible=(full[:,j]==0)&acceptable.any(1)
        gap=s.D[b.i,raw]
        near=np.where(acceptable,gap,1.e6).min(1)
        print(j,feasible.sum(),'by distance',np.histogram(near[feasible],[0,25,200,750,2500,1e7])[0],
              'by purchase',np.bincount(m[feasible],minlength=4),'source',[np.sum(feasible&acceptable[:,a:c].any(1)) for a,c in [(0,6),(6,7),(7,8),(9,14)]])
if __name__=='__main__':
    for ds in ['disjoint','complete']:headroom36(ds)
