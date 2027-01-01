from expected14 import *
def gen2(b,p,u,q,now,n):
    ds=next((key for key in DEV[:2] if b is cohort7(key)),'original')
    _,r=predictive(b,ds)
    out={'origin':(q,now,n)}
    prior=n[:,0]
    cost=.5+.25*selector(b,p)['agree']
    value=prior[:,None]*np.array([1.,1.,.25,.5,.5,1.,1.,1.])
    for j in [0,3,9,12]:
        for weight in [.05,.125,.25,.5]:
            before=(p*r[:,:,j+1]).sum(1)
            after=r[:,:,j+2]
            for kind in ['absolute','shift','centered','reweight']:
                if kind=='absolute':later=value+weight*after;skip=prior+weight*before
                if kind=='shift':later=value+weight*(after-before[:,None]);skip=prior
                if kind=='centered':later=value+weight*(after-(p*after).sum(1,keepdims=True));skip=prior
                if kind=='reweight':later=value*(1.+weight*after);skip=prior*(1.+weight*before)
                cont=(p*np.maximum(later-cost[:,None],0)).sum(1)-np.maximum(skip-cost,0)
                ranks=np.column_stack([skip,later[b.i,obs(b)]])
                out[(j,kind,weight)]=now+.2*cont,now,ranks
    return out
if __name__=='__main__':show(scenario_score(gen2))
