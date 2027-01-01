from scenarios14 import *
def gen(b,p,u,q,now,n):
    out={'origin':(q,now,n)}
    prior=n[:,0]
    cost=.5+.25*selector(b,p)['agree']
    observed=obs(b)
    for idx,tag in enumerate(['fallback','vague','dual','A','G','alternate','specific','weak']):
        for x in [.25,.5,.75,1.,1.25,1.5]:
            weight=np.array([1.,1.,.25,.5,.5,1.,1.,1.])
            if weight[idx]==x:continue
            weight[idx]=x
            later=prior[:,None]*weight
            cont=(p*np.maximum(later-cost[:,None],0)).sum(1)-np.maximum(prior-cost,0)
            full=now+.2*cont
            out[(tag,x)]=full,now,np.column_stack([prior,later[b.i,observed]])
    return out
if __name__=='__main__':show(scenario_score(gen))
