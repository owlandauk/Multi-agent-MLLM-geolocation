from locked15 import *
from groups12 import bootstrap
def evaluate(ds):
    with np.load(F15/ds/'boot.npz') as f:z=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    print(ds)
    for k in ['C11','111','local','110','onlyplan']:
        print(k,round(np.mean((z[k][1:]-np.maximum(0,z['five'][1:])).min(1)>1.e-9),5),metric(z[k]-z['C11']))
def parent():
    b=scoring('complete')
    y=cohort7('disjoint')
    j=np.argsort(b.tie)[np.searchsorted(np.sort(b.tie),y.tie)]
    assert np.array_equal(b.group[j],y.group)
    assert np.array_equal(b.med[j],y.med)
    for ds in DEV:assert not np.intersect1d(y.group,cohort7(ds).group).size
    with np.load(F15/'complete'/'arms.npz') as z:
        for key in ['111','110','local','C11']:
            if key in ['local','C11']:m=2*b.v+b.paid
            else:m=routes(b,z['q'+key],z['n'+key])
            k=z['t'+key][m,b.i]
            h=b.hit[b.i,k][j].astype(int)
            delta=np.column_stack([h-y.med,h-y.hit[y.i,five_medoid(y)]])
            print('parent',key,delta.sum(0),np.mean(bootstrap(delta,y.group).min(1)>0))
if __name__=='__main__':
    evaluate('disjoint')
    parent()
