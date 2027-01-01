from conservative26 import *
def mixture(b,p,u,q,now,n,simple):
    first=first_wave(b)
    prior=np.bincount(obs(b)[first],minlength=8)/first.sum()
    # Coarse and vague responses give no usable independent city fix.
    city=p[:,2:].sum(1)
    reliable=prior[2:].sum()
    new=p[:,5:].sum(1)
    diffuse=1.-p[:,0]
    # Robust expectation: reserve the fraction of uninformative V readings
    # for the immediate policy that assumes no value for new localization.
    weights={'local':city,'domain':reliable,'joint':city*reliable,'odds':city**2/(city**2+(1-city)**2),
             'margin':np.maximum(0,2*city-1),'min':np.minimum(city,reliable),
             'floor':np.maximum(0.,city+reliable-1.),'precise':np.maximum(0.,1.-2*p[:,0]),
             'novel':1.-new,'discount':city*diffuse}
    for key,w in weights.items():
        base=simple+w*(now-simple)
        for tag,z in [('tied',w),('valid',diffuse),('full',1.)]:
            yield (key,tag),base+z*(q-now),base
if __name__=='__main__':investigate(mixture)
