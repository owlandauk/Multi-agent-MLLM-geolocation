from confirm7 import *
from evidence7 import layers,estimates,resolve

def verify(s):
    z=layers(s)
    m,h,coverage,prior,fine,weights,local,regional=z
    p,q,_=estimates(s,z,1,1)
    i,D,a=s.i,s.D,s.a
    repeated=(D[:,9:,9:]<=200).sum(2)>1
    duplicate=(D[:,9:,6]<=200)|((D[:,9:,7]<=200)&s.spec[:,7,None])
    local_votes=weights.copy();wide_votes=weights.copy()
    local_votes[:,9:]*=1-.5*repeated
    wide_votes[:,9:]*=1-.5*duplicate
    medium=((local+regional)*local_votes[:,None]).sum(2)+2*p+q
    far=((local+2*regional)*wide_votes[:,None]).sum(2)+4*prior
    coarse=s.ok[:,7]&~s.spec[:,7]
    far+=2*coarse[:,None]/(1+(D[:,:,7]/3000)**2)
    def finish(v,u=medium):
        k=resolve(s,z,u,v,local=True)
        support=(D[:,:,:6]<=750).sum(2)
        protect=(support[i,a]>support[i,k])&~s.spec[i,k]
        return np.where(protect&(D[i,a,k]>200)&(D[i,a,k]<=2500),a,k)
    k=finish(far)
    assert np.array_equal(k,choose(s))
    out={'base':k}
    for r in [1500,2000,2500,3000]:
        exact=(wide_votes[:,None]*(D<=r)).sum(2)
        for tag,gate in [('coarse',coarse),('all',i>=0)]:
            out[str(r)+tag]=finish(far+gate[:,None]*exact,medium+gate[:,None]*exact)
            out['near'+str(r)+tag]=finish(far,medium+gate[:,None]*exact)
    return out
if __name__=='__main__':
    y=gains(verify)
    disp({k:v-y['base'] for k,v in y.items()})
