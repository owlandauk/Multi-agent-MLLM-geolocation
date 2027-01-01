from budget_compare import *
from prepare import split,archive,verify,QUOTAS,haversine,T
from obs_inference import predict
from obs_channel import sensor
from obs_screen import feat
from workflow import ProposalAgent7B,HierarchyAgent7B,VerifierAgent32B
def check(ds,rate):
    b=read(ds)
    base=ds.split('_')[0]
    key,aux,*_=split(base,ds!=base)
    s,idx=build(b,'mixed','support')
    s=np.column_stack([sensor(*feat(b,j),scheme="isolated") for j in (0,1)])
    x=select(b,np.where(b.x,np.where(b.v,s[:,1],s[:,0]),-np.inf),rate)
    exp=idx[b.i,b.v*2+x]
    src={r['id']:r for r in archive().data[base]['rows']}
    rows=[src[ident] for ident in aux['ids']]
    allowed=dict(V=b.v,X=x,N=b.nm)
    calls={k:np.zeros(len(x),bool) for k in 'BCGVNX'}
    def read_once(k):
        def read_row(i):
            assert not calls[k][i] and (k not in allowed or allowed[k][i]),(ds,i,k)
            calls[k][i]=True
            return rows[i][k]
        return read_row
    pred,pool=predict(b.i,b.tie,ProposalAgent7B(*map(read_once,'BCG')),HierarchyAgent7B(*map(read_once,'VN')),VerifierAgent32B(read_once('X')),*QUOTAS[key],keep=rate)
    assert np.array_equal(pool,b.x)
    for k,c in calls.items():assert np.all(c==allowed.get(k,True)),k
    mismatches=[]
    for i,(r,p) in enumerate(zip(rows,pred)):
        from dispatch import xy
        z=[r['B'],r['G'],r['V'],r['X'],*r['C'],*r['N']]
        if p!=xy(z[exp[i]]):mismatches.append((i,exp[i],[j for j,pt in enumerate(z) if xy(pt)==p]))
    print(ds,len(x),sum(x),len(mismatches),mismatches[:4],flush=True)
    return len(mismatches)
if __name__=='__main__':
    verify()
    assert sum(check(ds,rate) for ds in DS for rate in (.45,.4))==0
    QUOTAS.pop(DS[-1])
    verify()
