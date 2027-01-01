"""Integrate over the exact random action sequences instead of relying on one random seed."""
from evaluate_loop import *
from sequential import state,sensor

def controls(s,reader):
    cand,ok,d,b0,u=state(s)
    ch=[sensor(d,ok,t) for t in (750.,200.)]
    groups,masks=meta(s,reader)
    src=[C[3:],N]
    likelihood=[]
    for j,cols in enumerate(src):
        z=[np.ones_like(b0)]
        for col in cols:
            obs=np.where(ok,s.D[:,col][:,cand],np.inf).argmin(1)
            missing=~s.ok[:,col]
            if j:missing|=~s.city[:,col]
            obs[missing]=len(cand)
            z.append(z[-1]*ch[j][s.i,:,obs])
        likelihood.append(z)
    def fixed(n1,n2,power):
        w=b0*(likelihood[0][n1]*likelihood[1][n2])**power
        return s.hit(np.asarray(cand)[(u@w[:,:,None])[:,:,0].argmax(1)])
    with gzip.open(ROOT/(s.tag+'_hits.csv.gz'),'rt') as f:
        rows=list(csv.DictReader(f))
    assert [r['hashed_id'] for r in rows]==s.ids.tolist()
    def hits(key):return np.array([list(map(int,r['seq_'+key])) for r in rows])
    assert np.array_equal(fixed(3,5,1.),hits('all'))
    # Four fair coin choices; if all four ask for direct, last action must be name.
    random=sum(p*fixed(k,4-k,1.) for k,p in enumerate([1,4,6,5]))/16
    statistics={}
    for subset,mask in masks.items():
        def describe(diff):
            x=diff[mask]*100
            return dict(pp=x.mean(0).tolist(),macro=float(x.mean()))
        statistics[subset]={k:describe(hits(k)-random) for k in ('voi','eig','random')}
        statistics[subset]['random_expected_acc']=describe(random)['pp']
        for k in range(4):
            for power in (1.,.5,.25):
                statistics[subset][f'fixed_{k}_direct_{power}']=describe(fixed(k,4-k,power).astype(int)-random)
    print(s.tag,'vs exact random',[(k,round(v['macro'],3)) for k,v in statistics['all'].items() if isinstance(v,dict)],flush=True)
    return statistics

if __name__=='__main__':
    reader=Reader()
    a={}
    for ds in [DEV]+TEST:
        a[ds]=controls(init(reader.split(ds)),reader)
        gc.collect()
    dump('random_controls.json',a)

