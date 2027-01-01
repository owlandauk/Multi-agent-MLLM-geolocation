from locked11 import *
def metric11(name):
    b=cohort7(name)
    with np.load(F11/name/'boot.npz') as f:z=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    a=z['111'];d=a-np.maximum(0,z['five'])
    print(name,len(b.i),np.round((d[1:]>1.e-9).mean(0),3),round((d[1:].min(1)>1.e-9).mean(),5))
    print('vs8',np.rint(a[0]*len(b.i)/100).astype(int),'vs7',np.rint((a[0]-z['five'][0])*len(b.i)/100).astype(int))
    if name!='disjoint':return
    y=cohort7('complete')
    j=np.argsort(y.tie)[np.searchsorted(np.sort(y.tie),b.tie)]
    with np.load(F10/'complete'/'arms.npz') as f:
        m=routes(y,f['q111'],f['n111'])
        mask=f['t111'][m,y.i]
        full=y.hit[y.i,mask][j].astype(int)
    delta=np.column_stack([full-b.med,full-b.hit[b.i,five_medoid(b)]])
    _,group=np.unique(b.group,return_inverse=True)
    agg=np.zeros((group.max()+1,10),int)
    np.add.at(agg,group,delta)
    ng=len(agg)
    rng=np.random.default_rng(30001228)
    t=np.array([np.bincount(rng.integers(ng,size=ng),minlength=ng)@agg for _ in range(4000)])
    print('parent',delta.sum(0),np.mean(t.min(1)>0))
if __name__=='__main__':
    for name in ALL:metric11(name)
