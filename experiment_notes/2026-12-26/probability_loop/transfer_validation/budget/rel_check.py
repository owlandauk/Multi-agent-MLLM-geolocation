"""Swap the six direct coordinate calls. Hold the G,V,N,X models fixed."""
from bench import *
from rel_inference import predict
from rel_boot import matched as plans, revised
from cross_eval import load,decisions,scores,pick
from workflow import ProposalAgent7B,HierarchyAgent7B,VerifierAgent32B
from dispatch import xy,haversine
import sys,json,gzip
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from evidence import Reader,T
DIR=Path('/private/tmp/geo_pomdp_budget')
def evaluate(ds,reader):
    b=read(ds)
    q=np.load(DIR/(ds+'_q3.npz'))
    mask=q.get('mask',np.ones(len(b.x),bool))
    rows=[r for r,use in zip(reader.data[ds]['rows'],mask) if use]
    if ds==DS[2]:
        pts=json.load(gzip.open(DIR/'q3_y26.gz'))['rows']
        draws=[[p+[None,None,None] for p in pts[r['id']]] for r in rows]
    else:draws=[[r['Q'][5],*r['Q'][:5]] for r in rows]
    n=len(rows)
    vb,xb=[round(m.sum()*mask.mean()) for m in (b.v,b.x)]
    assert np.array_equal(b.tie[mask],[r['tie'] for r in rows])
    def hits(p,r):
        return (haversine(*p,*r['gt']) if p else np.inf)<=T
    assert np.array_equal(q['direct'][mask],np.array([hits(xy(z[0]),r) for z,r in zip(draws,rows)]))
    result={}
    for mode in ('half',):
        cache=load(ds)
        x=pick(cache,plans(cache)['gain_inactive'],cache.pool,cache.limit)
        assert np.array_equal(cache.tie,b.tie[mask])
        direct=[]
        for r,z in zip(rows,draws):
            a=[r['B'],*r['C']]
            direct.append(dict(q3=z,**{'7b':a,'7b_qdraw':[a[0],*z[1:]],'q3_7draw':[z[0],*a[1:]],'half':a[:3]+z[3:]})[mode])
        groups=b.group[mask]
        calls={k:np.zeros(n,bool) for k in 'BCGVNX'}
        def call(k):
            def ask(i):
                assert not calls[k][i]
                from dispatch import d,center,EMPTY
                if k=='N' and d(center(direct[i]),rows[i]['G'])<2000:
                    raise AssertionError('unpaid names')
                if k=='X':assert x[i]
                if k=='V':assert cache.v[i]
                calls[k][i]=True
                if k=='B':return direct[i][0]
                if k=='C':return direct[i][1:]
                return rows[i][k]
            return ask
        pred,pool=predict(range(n),b.tie[mask],ProposalAgent7B(*map(call,'BCG')),HierarchyAgent7B(*map(call,'VN')),VerifierAgent32B(call('X')),vb,xb)
        assert calls['V'].sum()==vb and calls['X'].sum()==round(.45*xb)
        h=np.array([hits(p,r) for p,r in zip(pred,rows)],int)
        result[mode]=dict(n=n,calls={k:int(t.sum()) for k,t in calls.items()},acc=(100*h.mean(0)).tolist())
        for key,ref in [('bare7',b.labels[mask,0]),('bare32',b.labels[mask,3]),('v3',b.ref[mask]),('q3',q['direct'][mask]),('q3med',q['med'][mask])]:
            result[mode][key]=(h-ref).sum(0).tolist()
        assert calls['N'].sum()==int(cache.name_count)
        sel=calls['V']*2+calls['X']
        assert np.array_equal(h,cache.hit[cache.i,revised(cache)[sel,cache.i]])
        print(ds,n,'verified',result[mode]['calls'],result[mode]['q3med'],flush=True)
    return result
if __name__=='__main__':
    reader=Reader()
    for ds in [DS[1],DS[0],DS[2]]:evaluate(ds,reader)
