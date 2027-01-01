from evaluate_transfer import *
from candidate import decide
from workflow import batch,ProposalAgent7B,HierarchyAgent7B,VerifierAgent32B
from sequential_gain import REGIONAL
from dispatch import haversine
def check(ds,small):
    key,b,t,r,f=split(ds,small)
    expected=banks(ds,b,t,f)['all']
    by_id={q['id']:q for q in archive().data[ds]['rows']}
    rows=[by_id[ident] for ident in b['ids']]
    calls={k:np.zeros(len(rows),int) for k in 'BCGVNX'}
    def read(k):
        def ask(i):
            assert calls[k][i]==0
            calls[k][i]+=1
            return rows[i][k]
        return ask
    args=(ProposalAgent7B(*map(read,'BCG')),HierarchyAgent7B(*map(read,'VN')),VerifierAgent32B(read('X')))
    initial,trace=batch(range(len(rows)),[z['tie'] for z in rows],*args,*QUOTAS[key],strategy=REGIONAL)
    v,x,el=r[-1]
    assert np.array_equal(trace['V'],v) and np.array_equal(trace['X'],x) and np.array_equal(trace['eligible'],el)
    for k,c in calls.items():
        assert np.array_equal(c,dict(V=v,X=x,N=b['refn']).get(k,np.ones(len(rows)))),k
    def score(p,z):
        return (haversine(*p,*z['gt']) if p else np.inf)<=T
    actual=[];base=[];bare7=[];bare32=[]
    for i,z in enumerate(rows):
        p=decide([z['B'],*z['C']],z['G'],z['N'] if trace['N'][i] else (),
                 z['V'] if v[i] else None,z['X'] if x[i] else None)
        coords=[z['B'],z['G'],z['V'],z['X'],*z['C'],*z['N']]
        j=expected['idx'][i,int(v[i])*2+int(x[i])]
        assert p==xy(coords[j]),(ds,i,j,x[i],v[i])
        actual.append(score(p,z))
        base.append(score(initial[i],z))
        bare7.append(score(xy(z['B']),z))
        bare32.append(score(xy(z['X']),z))
    h=np.array(actual,dtype=int)
    assert np.array_equal(h,hits(expected,v,x)) and np.array_equal(base,hits(t,v,x))
    assert np.array_equal(bare32,b['x_hit'])
    stats=dict(accuracy=(100*h.mean(0)).tolist(),n=len(rows),V=int(v.sum()),X=int(x.sum()),N=int(trace['N'].sum()))
    for name,other in [('bare7',bare7),('bare32',bare32),('v3',t['ref']),('frozen',base)]:
        stats[name]=paired(h-np.asarray(other),b['group'])
    print(key,'verified',[(k,round(stats[k]['macro'],3)) for k in ('bare7','bare32','v3','frozen')],flush=True)
    return key,stats
if __name__=='__main__':
    verify()
    out={}
    for ds,small in reversed(SPLITS):
        key,item=check(ds,small)
        out[key]=item
        if small:QUOTAS.pop(key)
        (DIR/'bare_candidate.json').write_text(json.dumps(out,indent=1))
    verify()
