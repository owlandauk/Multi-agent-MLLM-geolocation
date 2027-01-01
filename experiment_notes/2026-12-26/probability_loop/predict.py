"""Frozen, label-blind policies. Return a column index per image. No fitting or scoring."""
from fusion import C,N,Q,X,V,G,B,scale,groups_for,medfast,mbr,combine,best,global_vote,np

def solo7(s):
    """Requires 7B direct, named, hierarchy outputs and 7B country distribution."""
    groups=groups_for([],False,True)
    f=lambda h:scale(s,h,x=False,rule='city',fine=500)
    base=f(s.A)
    regional=f(mbr(s,C,'regional'))
    pooled=f(best(s,global_vote(s,groups,'soft',False),C))
    free=scale(s,s.A,x=False,rule='off',fine=500)
    # Compare each candidate once, without carrying forward a duplicated likelihood.
    z=combine(s,base,regional,groups,'sl')
    z=combine(s,z,pooled,groups,'sl')
    z=combine(s,z,free,groups,'sl',aux=True)
    nearby=(s.supports(V,C,200)>=2)|(s.city[:,G]&(s.d(V,G)<200))
    return np.where((s.d(V,z)<750)&s.street[:,V]&nearby,V,z)

def v3_inputs(s):
    """Same 7B and 32B outputs as V3, before the post-hoc guard."""
    alternate=mbr(s,C,'soft')
    anchor=combine(s,s.A,alternate,groups_for([],True,True),'sl',kernel='soft')
    return scale(s,anchor,rule='city',fine=500)

def mixed_no32(s):
    """7B and five Qwen3 draws, with no 32B signal or learned routing."""
    votes=global_vote(s,groups_for(Q,False,True),'soft',shrink=False)
    return scale(s,best(s,votes,C+Q),x=False,rule='city',fine=500)

def mixed_full(s):
    """7B + 32B + Q3 five samples. No Q3 T0 and no trained router."""
    groups=groups_for(Q,True,True)
    f=lambda h:scale(s,h,rule='city',fine=500)
    return combine(s,f(medfast(s,C+Q)),f(mbr(s,C+Q,'regional')),groups,'sl')

def guarded_200(s):
    """Exploratory: only V3 inputs, including X (32B). Selected post hoc."""
    h=medfast(s,C+[X,V])
    b=np.where((s.d(s.A,h)>25)&(s.d(h,X)<750),h,s.A)
    old=scale(s,b,rule='redirect',fine=500)
    local=v3_inputs(s)
    return np.where((s.d(old,local)<=200)|~s.valid(old),local,old)

