"""Test pre-call feature isolation and equivalence on the development data."""
from combined import *
import copy
d=json.load(gzip.open(sys.argv[1]))['im2gps3k']
s=Split(d,'im2gps3k')
for branch in (X,V):
    masked=copy.deepcopy(s)
    masked.P[:,branch]=np.nan
    masked.cc[:,branch]=''; masked.src[:,branch]=''
    masked.street[:,branch]=masked.city[:,branch]=masked.ok[:,branch]=False
    masked.D[:,branch,:]=masked.D[:,:,branch]=1e6
    masked.H[:,branch,:]=False
    for extra in [False,True]:
        assert np.array_equal(features(s,branch,extra),features(masked,branch,extra))
        assert np.array_equal(variant(s,extra,branch),variant(masked,extra,branch))
        for t in (s,masked):
            pre=scale(t,t.med(C+Q) if extra else t.A,v=branch!=V,x=branch!=X,rule='redirect',fine=500)
            if t is s: orig=pre
            else: assert np.array_equal(orig,pre)
print('V/X withheld: no effect on features and fallback choices')
t=copy.deepcopy(s)
t.names=~s.names
t.P[:,Q]=np.nan
t.cc[:,Q]=''
t.D[:,Q,:]=t.D[:,:,Q]=1e6
t.H[:,Q,:]=False
assert np.array_equal(features(s),features(t))
assert np.array_equal(variant(s,False),variant(t,False))
print('Q3 withheld: no effect on features and fallback choices')
for key,j in catalog(s).items():
    if key=='S_city_999': assert np.array_equal(variant(s,False),j)
    if key=='Q_Mix_city_fine':assert np.array_equal(variant(s,True),j)
print('Combined policy matched scale selection')
