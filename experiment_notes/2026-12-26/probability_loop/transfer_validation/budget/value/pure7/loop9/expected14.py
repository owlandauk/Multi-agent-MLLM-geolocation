from held14 import *
def gen(b,p,u,q,now,n):
    ds=next((key for key in DEV[:2] if b is cohort7(key)),'original')
    _,r=predictive(b,ds)
    out={'origin':(q,now,n)}
    prior=n[:,0]
    cost=.5+.25*selector(b,p)['agree']
    value=prior[:,None]*np.array([1.,1.,.25,.5,.5,1.,1.,1.])
    current=u[:,:,0]+.25*u[:,:,3]+.5*u[:,:,6]
    for j in [0,3,6,9,12,15]:
        for weight in [.5,1.,2.]:
            for kind in ['both','next','first','substitute']:
                w=0. if kind=='first' else weight
                later=value+w*r[:,:,j+2]
                skip=prior+w*(p*r[:,:,j+1]).sum(1)
                price=cost
                cont=(p*np.maximum(later-price[:,None],0)).sum(1)-np.maximum(skip-price,0)
                today=now+.2*(p*(r[:,:,j]*weight-current*(kind=='substitute'))).sum(1)*(kind!='next')
                ranks=np.column_stack([skip,later[b.i,obs(b)]])
                out[(j,kind,weight)]=today+.2*cont,today,ranks
    return out
if __name__=='__main__':show(scenario_score(gen))
