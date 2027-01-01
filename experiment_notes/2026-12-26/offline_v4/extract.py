"""Run in the experiments root. Stream only the columns needed for replay."""
import gzip, json, hashlib, sys, math
from pathlib import Path
sys.path.insert(0,'routing_20261226')
from routing import REPORTS, gate as g, sha, Q3, DEV
digest=lambda x: hashlib.sha256(x.encode()).hexdigest()[:20]
def pt(r,c=False):
    return [r.get('lat' if c else 'pred_lat'),r.get('lon' if c else 'pred_lon'),
            r.get('country' if c else 'pred_country'),r.get('city' if c else 'pred_city'),r.get('geocode_source')]
data={}
for ds,p in REPORTS.items():
    rep=json.load(open(p))
    assert sha(DEV/'frozen_rule_v3.json')==rep['rule_sha256']
    files={k:v['path'] for k,v in rep['inputs'].items()}
    if ds!='yfcc26k':
        files.update(q5=Q3/f'{ds}_navig_q3vl8b_n5.json',qg=Q3/f'{ds}_georeasoner_greedy_raw.json')
    hashes={k:sha(f) for k,f in files.items()}
    for k,item in rep['inputs'].items(): assert hashes[k]==item['sha256']
    src={k:g.load(f) for k,f in files.items()}
    assert len(src['bare'])==rep['n']
    assert all(v.keys()==src['bare'].keys() for v in src.values())
    rows=[]
    for i,b in sorted(src['bare'].items()):
        R={k:v[i] for k,v in src.items()}
        assert all(r.get('error') is None and all(abs(r[k]-b[k])<1e-6 for k in ('gt_lat','gt_lon')) for r in R.values())
        r=dict(id=digest(i),group=digest(i.split('_')[-1] if ds=='im2gps3k' else i),
               tie=hashlib.sha256(('routing-1/'+i).encode()).hexdigest()[:16],gt=[b['gt_lat'],b['gt_lon']])
        for k,name in zip('BGVX',('bare','greedy','pipeline','b32')): r[k]=pt(R[name])
        for k,name in [('C','coord_n5'),('N','n5'),('Q','q5')]:
            if name in R:
                r[k]=[pt(z,True) for z in R[name]['candidates']]
        if 'qg' in R:
            q=R['qg']['samples'][0]
            r['named']=bool(q.get('country') or q.get('city'))
        rows.append(r)
    data[ds]=dict(hashes=hashes,rule=rep['rule'],v3=rep['per_t'],rows=rows)
    del src
sys.stdout.buffer.write(gzip.compress(json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode(),compresslevel=3,mtime=0))
