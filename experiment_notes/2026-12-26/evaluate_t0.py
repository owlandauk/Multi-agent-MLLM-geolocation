"""Evaluate the T0 outputs as soon as each entire split passes integrity checks."""
import json
import sys
import time
from pathlib import Path
from routing import gate, paired, hit, pct, load_split, sha, Q3, REPORTS
import numpy as np
from routing import SEED




def boot(x):
    # Re-draw images with their observed decisions fixed. Preserve the 5 linked outcomes.
    v,c=np.unique(x,axis=0,return_counts=True)
    draws=np.random.default_rng(SEED).multinomial(len(x),c/len(x),size=10000)
    acc=100*draws@v/len(x)
    return np.percentile(np.column_stack([acc,acc.mean(1)]),[2.5,97.5],axis=0).round(4).tolist()




OUT=Path(__file__).resolve().parent
HF=Path('q3_t0_44_20261226')
LOCK=json.loads((OUT/'policy.json').read_text())
assert LOCK['source']==sha(OUT/'routing.py')
assert LOCK['gate']==sha('bare_anchored_v3_dev_20261212/select_anchor_gate.py')
def report(ds,path,kind):
    rows,cfg,hashes=load_split(ds)
    raw=gate.load(path)
    assert len(rows)==len(raw)
    points=[]
    for r in rows:
        rec=raw[r['id']]
        assert rec['error'] is None and isinstance(rec['raw_response'],str)
        assert abs(r['gt'][0]-rec['gt_lat'])<1e-6 and abs(r['gt'][1]-rec['gt_lon'])<1e-6
        points.append(gate.point(rec))
    assert len(points)==len(rows)
    h0=hit(points,rows)
    h5=hit([r['q5'] for r in rows],rows)
    original=json.loads(REPORTS[ds].read_text())
    src={k:gate.load(v['path']) for k,v in original['inputs'].items() if k in gate.SOURCES}
    src['bare']=raw
    inputs=gate.prepare(src,cfg['r'],gate.load(hashes['direct']['path']),gate.load(hashes['b32']['path']))
    assert [r['id'] for r in inputs]==[r['id'] for r in rows]
    anchor=[r['anchors']['medoid6'] for r in inputs]
    h6=hit(anchor,rows)
    hv3=hit([gate.decide(r,cfg)[0] for r in inputs],rows)
    # Hybrid transfer of only bare and coord_n5. All other v3 inputs are fixed.
    threshold=LOCK['policy']['V']['radius']
    selective=hit([r['V'] if r['named'] and a and r['V'] and
                   gate.haversine(*a,*r['V'])<=threshold else a for a,r in zip(anchor,rows)],rows)
    result={'precision':kind,'n':len(rows),'valid':sum(p is not None for p in points),
            'bare':pct(h0),'medoid5':paired(h5,h0),'medoid6':paired(h6,h0),
            'v3_anchor_only':paired(hv3,h0),'ci_v3_anchor_only':boot(hv3-h0),
            'medoid6_named_descent':paired(selective,h0),
            'file':str(path),'sha256':sha(path),'policy_sha256':sha(OUT/'policy.json'),
            'v3_rule_sha256':original['rule_sha256'],'inputs':hashes}
    dest=OUT/f'{ds}_{kind}_eval.json'
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False))
    tmp.replace(dest)
    print(ds,kind,'n',len(rows),'valid',result['valid'],'bare',pct(h0),'anchor-only',pct(hv3),flush=True)

def main():
    done=set()
    todo={('vllm_bf16',ds):Q3/f'{ds}_navig_q3vl8b_t0.json' for ds in ('im2gps3k','yfcc4k')}
    todo.update({('hf_fp16',ds):HF/f'{ds}_navig_q3vl8b_t0_hf_fp16.json' for ds in ('im2gps3k','yfcc4k')})
    while True:
        for (kind,ds),path in todo.items():
            if (kind,ds) in done or not path.exists():
                continue
            data=json.loads(path.read_text())
            n=2997 if ds=='im2gps3k' else 4536
            if data['total']==data['completed']==n and data['request_failures']==0 and data['temperature']==0:
                report(ds,path,kind)
                done.add((kind,ds))
        if '--once' in sys.argv or all(('vllm_bf16',ds) in done for ds in ('im2gps3k','yfcc4k')):
            break
        if (Q3/'chain_recovery.exit').exists() and (HF/'hf44.exit').exists():
            break
        time.sleep(60)

if __name__=='__main__':
    main()
