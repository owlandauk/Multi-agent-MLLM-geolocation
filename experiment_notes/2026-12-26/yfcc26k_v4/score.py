"""Evaluate the two locked YFCC26k endpoints only after all image IDs are present."""
import os
from engine import *


def predict(label, x):
    scores=np.zeros((len(x),5))
    with np.load(label+'.npz',allow_pickle=False) as trees:
        assert len(trees.files)==96
        for key in trees.files:
            t=trees[key]
            node=np.zeros(len(x),dtype=int)
            for _ in range(len(t)):
                rows=np.flatnonzero(t[node,0]>=0)
                if not rows.size:break
                cur=node[rows]
                larger=x[rows,t[cur,2].astype(int)]>t[cur,3]
                node[rows]=t[cur,larger.astype(int)].astype(int)
            assert np.all(t[node,0]<0)
            scores+=t[node,4:]
    return (scores/96.).mean(1)


def paired(s,p):
    points=[tuple(s.P[i,j]) if s.ok[i,j] else None for i,j in enumerate(p)]
    h=gate.hit_vectors(points,[{'gt':gt} for gt in s.gt])
    assert np.array_equal(s.hit(p),np.array([h[t] for t in T]).T)
    r=summary(s,p)
    r.update(uncertainty(s.hit(p).astype(int)-s.h0,None))
    r['strict_five']=min(r['net'])>0
    return r


def evaluate(src,tag,save=False):
    s=Split(src,tag)
    assert s.P.shape==(s.n,20,2)
    xscore=predict('v4',features(s,X,True))
    qscore=predict('lite',before(s,[19]))
    xm=xscore>.001
    qm=qscore>.001
    v4=np.where(xm,variant(s,True),variant(s,True,X))
    anchor=np.where(qm,s.med(C+[19]+Q),s.med(C+[19]))
    lite=scale(s,anchor,x=False,rule='off',fine=500)
    # The original gate may fall back to M when both A and G are invalid.
    fallback=~s.valid(anchor)&~s.valid(G)
    results={'n':s.n,'km':T.tolist(),'V3':summary(s,s.base),'V4':paired(s,v4),'V4-Lite':paired(s,lite)}
    results['V4'].update(calls=int(xm.sum()),branch='32B')
    results['V4-Lite'].update(calls=int(qm.sum()),branch='five extra draws',
                              mean_q3_draws=1+5*float(qm.mean()),missing_anchor_and_G=int(fallback.sum()))
    raw=np.array(results['V4']['p']+results['V4-Lite']['p'])
    ix=np.argsort(raw)
    holm=np.minimum(1,np.maximum.accumulate(raw[ix]*np.arange(len(raw),0,-1)))[np.argsort(ix)]
    for i,k in enumerate(['V4','V4-Lite']):
        results[k]['holm_across_ten']=holm[5*i:5*i+5].tolist()
    if save:
        with gzip.open('paired_hits.csv.gz','wt') as f:
            w=csv.writer(f)
            w.writerow(['row_hash','x_score','q_score','use_x','extra_five','v3','v4','lite'])
            for i in s.i:
                codes=[''.join(map(str,s.H[i,j[i]].astype(int))) for j in (s.base,v4,lite)]
                w.writerow([s.ids[i],xscore[i],qscore[i],int(xm[i]),int(qm[i]),*codes])
    return results


def point(row,candidate=False):
    keys=('lat','lon','country','city') if candidate else ('pred_lat','pred_lon','pred_country','pred_city')
    return [row.get(k) for k in keys]+[row.get('geocode_source')]


def load_inputs(plan,with_chunks=True):
    report=json.loads(Path('../yfcc26k_bare_anchored_v2_test_20261211/rep_v3.json').read_bytes())
    assert report['n']==21423
    assert sha('../bare_anchored_v3_dev_20261212/frozen_rule_v3.json')==report['rule_sha256']
    src={}
    for k,item in report['inputs'].items():
        assert sha(item['path'])==item['sha256']==plan['v3'][k]
        src[k]=gate.load(item['path'])
    assert len(src['bare'])==21423 and all(s.keys()==src['bare'].keys() for s in src.values())
    pred={}
    if with_chunks:
        meta=json.load(open('protocol.json'))
        done=json.load(open('complete.json'))
        assert done['protocol']==sha('protocol.json') and meta['script']==sha('infer.py')
        assert meta['base_sha256']==plan['v3']['bare'] and meta['rows']==done['rows']==21423
        for i in range(0,21423,meta['chunk']):
            for r in json.load(open(f'chunks/{i:05}.json')):
                assert r['photo_id'] not in pred and len(r['Q'])==5 and len(r['raw'])==7
                pred[r['photo_id']]=r
        assert pred.keys()==src['bare'].keys()
    rows=[]
    for pid,b in sorted(src['bare'].items()):
        R={k:v[pid] for k,v in src.items()}
        assert all(r.get('error') is None and all(abs(r[k]-b[k])<1e-6 for k in ('gt_lat','gt_lon')) for r in R.values())
        rid=hashlib.sha256(pid.encode()).hexdigest()[:20]
        r=dict(id=rid,group=rid,tie=rid,gt=[b['gt_lat'],b['gt_lon']])
        for k,name in zip('BGVX',('bare','greedy','pipeline','b32')):r[k]=point(R[name])
        for k,name in [('C','coord_n5'),('N','n5')]:
            r[k]=[point(z,True) for z in R[name]['candidates']]
            assert len(r[k])==5
        if with_chunks:
            q=pred[pid]
            r.update(named=q['named'],Q=q['Q']+[q['T0']])
        rows.append(r)
    return dict(rows=rows,rule=report['rule'],v3=report['per_t'])


if __name__=='__main__':
    os.chdir(Path(__file__).resolve().parent)
    plan=json.load(open('plan.json'))
    assert all(sha(f)==h for f,h in plan['files'].items())
    if '--preflight' in sys.argv:
        src=load_inputs(plan,False)
        s=Split(src,'yfcc26k')
        print('Matched V3',s.n,summary(s,s.base)['acc'])
        sys.exit(0)
    results=evaluate(load_inputs(plan),'yfcc26k',True)
    results.update(plan=sha('plan.json'),protocol=sha('protocol.json'),validity=json.load(open('complete.json')))
    dest=Path('results.tmp')
    dest.write_text(json.dumps(results,indent=2,allow_nan=False))
    dest.replace('results.json')
    for k in ('V3','V4','V4-Lite'):
        print(k,results[k]['acc'],results[k]['net'],results[k].get('strict_five'))

