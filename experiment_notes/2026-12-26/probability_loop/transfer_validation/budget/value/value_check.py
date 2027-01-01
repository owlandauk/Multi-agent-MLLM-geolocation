"""Assert that precomputed branches reproduce true masked callback acquisition."""
import gzip,json,sys
from value_inference import predict
from dv_validate import scores
from workflow import ProposalAgent7B,HierarchyAgent7B,VerifierAgent32B
from dispatch import center,d,haversine
from correlated_eval import *

def check(name,rows,choice='345'):
    b=cohort(name,choice)
    ds=name if name in DS[:2] else DS[2]
    allrows={r['tie']:r for r in rows[ds]['rows']}
    src=[allrows[t] for t in b.tie]
    if ds==DS[2]:
        pts=json.load(gzip.open(ROOT/'q3_full.gz'))['rows']
        draws=[[pts[r['id']][int(k)]+[None,None,None] for k in choice] for r in src]
    else:draws=[[r['Q'][int(k)-1] for k in choice] for r in src]
    direct=[[r['B'],*r['C'][:2],*z] for r,z in zip(src,draws)]
    q=first_stage(b.D[:,:7,:7],b.a,b.q)
    ranks=np.column_stack([scores(feat(b,np.full(len(b.i),u,bool)))[0][:,0] for u in (0,1)])
    expected=schedule(b,q,ranks)
    calls={k:np.zeros(len(b.i),bool) for k in 'BCGVNX'}
    def action(k):
        def ask(i):
            assert not calls[k][i]
            if k=='N':assert d(center(direct[i]),src[i]['G'])>=2000
            if k=='V':assert expected[i]>=2
            if k=='X':assert expected[i]%2
            calls[k][i]=True
            if k=='B':return direct[i][0]
            if k=='C':return direct[i][1:]
            return src[i][k]
        return ask
    points=predict(b.i,b.tie,ProposalAgent7B(*map(action,'BCG')),HierarchyAgent7B(*map(action,'VN')),
                   VerifierAgent32B(action('X')),int(b.vquota),int(b.xquota))
    assert np.array_equal(expected,2*calls['V']+calls['X'])
    assert calls['X'].sum()==b.limit and calls['V'].sum()==b.vquota
    assert all(calls[k].all() for k in 'BCG')
    if name!='disjoint':assert calls['N'].sum()==int(b.name_count)
    h=np.array([(haversine(*p,*r['gt']) if p else np.inf)<=np.array([1,25,200,750,2500]) for p,r in zip(points,src)],int)
    target=outcomes(b)[0,expected,b.i]
    assert np.array_equal(h,target),np.where((h!=target).any(1))[0][:12]
    print(name,choice,len(src),{k:int(calls[k].sum()) for k in 'VNX'},(h-b.med).sum(0),flush=True)

if __name__=='__main__':
    data=json.load(gzip.open(ROOT.parent/'geo_research_dec26'/'replay.json.gz'))
    for name in sys.argv[1:]:check(name,data)
