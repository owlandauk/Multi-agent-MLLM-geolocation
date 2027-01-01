from allocation import *
from workflow import batch,ProposalAgent7B,HierarchyAgent7B,VerifierAgent32B
from dispatch import haversine
def check_agents(ds,strategy=None):
    b=data(ds)
    rows=archive().data[ds]['rows']
    assert [r['id'] for r in rows]==b['ids'].tolist()
    calls={k:np.zeros(len(rows),int) for k in 'BCGVNX'}
    def read(k):
        def ask(i):
            assert calls[k][i]==0
            calls[k][i]+=1
            return rows[i][k]
        return ask
    args=(ProposalAgent7B(*map(read,'BCG')),HierarchyAgent7B(*map(read,'VN')),VerifierAgent32B(read('X')))
    points,trace=batch(range(len(rows)),[z['tie'] for z in rows],*args,*QUOTAS[ds],strategy=strategy)
    if strategy is None:
        v,x,el=dict(options(ds,b))['floor_mix'][-1]
    elif strategy.regional:
        from check_regional import regional_plans
        b,_,policies,_=regional_plans(ds,b)
        v,x,el=policies['main'][-1]
    else:
        from paired_policy import info,names
        v,x,el=info(ds,b,names(ds,b),strategy)[-1]
    expected=dict(V=v,X=x,N=b['refn'],eligible=el)
    for k,m in expected.items():
        assert np.array_equal(trace[k],m),(k,(trace[k]!=m).sum())
    for k,a in calls.items():
        assert np.array_equal(a,expected.get(k,np.ones(len(v)))),k
    actual=[]
    for i,(p,z) in enumerate(zip(points,rows)):
        coords=[z['B'],z['G'],z['V'],z['X'],*z['C'],*z['N']]
        t=coords[b['idx'][i,int(v[i])*2+int(x[i])]]
        assert p==xy(t),(i,p,xy(t))
        actual.append((haversine(*p,*z['gt']) if p else np.inf)<=T)
    assert np.array_equal(actual,hits(b,v,x))
    print(ds,len(rows),'agent output and calls verified',flush=True)
if __name__=='__main__':
    from sequential_gain import CANDIDATE,LOOKAHEAD,REGIONAL
    for ds in ['yfcc4k',DEV,'yfcc26k']:
        check_agents(ds)
        check_agents(ds,CANDIDATE)
        check_agents(ds,LOOKAHEAD)
        check_agents(ds,REGIONAL)
