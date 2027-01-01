"""One fixed-budget 7B terminal rule, on a masked view of the observations."""
import numpy as np
from evidence7 import layers,estimates,resolve

def choose(s,sl=True,dst=True,without=''):
    z=layers(s)
    m,h,coverage,prior,fine,weights,local,regional=z
    p,q,_=estimates(s,z,sl,dst)
    i,D,a=s.i,s.D,s.a
    # Discount repeated local names for city selection. At long range a
    # duplicate of the original geocode or V is also not a fresh observation.
    repeated=(D[:,9:,9:]<=200).sum(2)>1
    duplicate=(D[:,9:,6]<=200)|((D[:,9:,7]<=200)&s.spec[:,7,None])
    local_votes=weights.copy()
    wide_votes=weights.copy()
    if without!='repeat':
        local_votes[:,9:]*=1-.5*repeated
        wide_votes[:,9:]*=1-.5*duplicate
    medium=((local+regional)*local_votes[:,None]).sum(2)
    if without!='opinion':medium+=2*p+q
    far=((local+2*regional)*wide_votes[:,None]).sum(2)
    if without!='prior':far+=4*prior
    # A fallback is evidence only at continental distances, never a fine target.
    if without!='coarse':
        coarse=s.ok[:,7]&~s.spec[:,7]
        far+=2*coarse[:,None]/(1+(D[:,:,7]/3000)**2)
    k=resolve(s,z,medium,far,local=True)
    if without=='guard':return k
    support=(D[:,:,:6]<=750).sum(2)
    protect=(support[i,a]>support[i,k])&~s.spec[i,k]
    return np.where(protect&(D[i,a,k]>200)&(D[i,a,k]<=2500),a,k)
