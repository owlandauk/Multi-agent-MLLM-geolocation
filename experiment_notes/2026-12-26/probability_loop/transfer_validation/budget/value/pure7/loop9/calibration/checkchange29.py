from locked29 import *
def verify(ds):
    src=cohort7(ds)
    b=scoring(ds)
    folders=[F24,F28,F29]
    prev=None
    for folder in folders:
        with np.load(folder/ds/'arms.npz') as z:
            code=routes(src,z['q111'],z['n111'])
            point=z['t111'][code,b.i]
            h=b.hit[b.i,point]
            if prev is not None:
                assert np.array_equal(prev[0],code)
                changes=point!=prev[1]
                err=h-prev[2]
                print(ds,folder.name,changes.sum(),np.maximum(err,0).sum(0),np.minimum(err,0).sum(0))
            prev=code,point,h
if __name__=='__main__':
    for ds in ALL:verify(ds)
