"""Paired effects of allocation under each of two location estimators."""
from locked37 import *
def split37(ds):
    with np.load(F37/ds/'boot.npz') as f:z=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    with np.load(F37/ds/'arms.npz') as a:
        assert str(a['model'])==ver37()
        for key1,key2 in [('onlyplan','111'),('onlynow','110'),('onlysimple','simple')]:
            for field in ('q','n'):assert np.array_equal(a[field+key1],a[field+key2])
            assert np.array_equal(a['t'+key1],a['tC11'])
            assert np.array_equal(a['t'+key2],a['t111'])
    print(ds)
    for x,y in [('111','C11'),('onlyplan','C11'),('onlyplan','onlynow'),('onlyplan','onlysimple'),('111','110'),('111','simple'),('111','previous')]:
        d=z[x]-z[y]
        print(x,y,metric(d),round((d[1:].mean(1)>1.e-9).mean(),4))
    print('looc',np.round([(z['111']-z[k])[0].mean() for k in ['011','101','110']],4))
    print('wins',np.round(np.mean((z['111']-np.maximum(0,z['five']))[1:]>1.e-9,0),4))
if __name__=='__main__':
    for ds in ALL:split37(ds)
