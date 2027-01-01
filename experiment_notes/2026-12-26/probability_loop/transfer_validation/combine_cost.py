"""Stratum-weighted mean over the disjoint set, paying only for requested branches."""
import json
from pathlib import Path
D=Path(__file__).resolve().parent
def combine():
    plan=json.loads((D/'pilot.json').read_text())
    data={s:{r['key']:r for r in map(json.loads,(D/(s+'.jsonl')).read_text().splitlines())} for s in ('7b','32b')}
    result={}
    for metric in ('engine','wall','calls','tokens'):
        agg={}
        for r in plan['rows']:
            k=r['key']
            t={**data['7b'][k]['timing'],**data['32b'][k]['timing']}
            common='BCG'+r['N']*'N'
            for policy,tags in dict(bare7='B',bare32='X',v3=common+'V'+r['X3']*'X',regional=common+r['V']*'V'+r['X']*'X').items():
                agg[policy]=agg.get(policy,0.)+r['weight']*sum(t[j][metric] for j in tags)
        agg['reduction_vs_v3']=1-agg['regional']/agg['v3']
        result[metric]=agg
    result.update(n=len(plan['rows']),sha=plan['sha'],protocol='single GPU warm branch replay, weighted by archived route frequencies')
    (D/'cost.json').write_text(json.dumps(result,indent=2))
    print(result)
if __name__=='__main__':combine()
