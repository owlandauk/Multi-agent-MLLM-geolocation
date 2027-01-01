"""Decode the two disjoint specialist shards, separating evaluation labels."""
from jobs import BASE_DIR,OUT,verify,jobs,pilot,sha
import json
import numpy as np
from policy import COST,AGENTS,read,dataset
def decode_shard(folder,rows,obs):
    spec=verify(folder,rows)
    seconds=dict.fromkeys(AGENTS,0.)
    for j in range(0,len(rows),24):
        q=json.loads((folder/f'{j:05d}.json').read_bytes())
        for a,s in q['stages'].items():
            seconds[a]+=s['wall_s']
            for i,text in enumerate(s['raw']):
                _,r=rows[j+i]
                o=obs.setdefault(r['id'],{})
                assert a not in o
                value=pilot.decode(a,r,text)
                status='valid' if value is not None else 'abstain' if text.strip().upper().startswith('NONE') else 'invalid'
                o[a]=(value,status)
    return spec,seconds

def collection():
    rows=jobs()
    sealed=json.loads((OUT/'sealed.json').read_bytes())
    assert sealed['total']==4000 and sealed['code']==sha((OUT/'gpu.sha256').read_bytes())
    obs={}
    pilot_spec,t0=decode_shard(BASE_DIR/'specialists/cache',rows[:216],obs)
    spec,t1=decode_shard(OUT/'cache',rows[216:],obs)
    assert spec==pilot_spec and len(obs)==4000
    data,cost=read(BASE_DIR/'cache')
    assert set(data)==set(obs)
    costs=dict(names=float(COST[1]),address=float(COST[2]),full=cost['full'],plan=cost['plan'],zoom=cost['guided'],stop=0.)
    costs.update({a:(t0[a]+t1[a])/4000 for a in AGENTS})
    return data,obs,costs

def build(data,obs,offset):
    rows=jobs()
    manifest={r['id']:r for d,r in rows}
    keys={r['id'] for _,r in rows[2*offset:]}
    subset={i:r for i,r in data.items() if i in keys}
    sets={}
    for ds in pilot.IMAGES:
        v,p,t=dataset(ds,subset)
        with np.load(OUT/(ds+'_paid.npz')) as z:
            assert np.array_equal(z['ids'][offset:],v.ids)
            paid=z['paid'][offset:];codes=z['codes'][offset:]
        assert len(v.ids)==2000-offset
        v.base=p.branches[:,0]
        p.views=dict(names=paid[:,:5],address=paid[:,5:],full=p.full[:,None],zoom=p.guided[:,None])
        t.status={}
        for a in AGENTS:
            values=[];states=[]
            for i,key in enumerate(v.ids):
                ans,status=obs[key][a]
                if ans is None:ans=[np.nan]*2
                elif a=='challenge':
                    ix=codes[i,manifest[key]['hyps'].index(ans)]
                    assert 0<=ix<7
                    ans=v.initial[i,ix]
                    if not np.isfinite(ans).all():status='unresolved'
                values.append(ans);states.append(status)
            p.views[a]=np.array(values)[:,None]
            t.status[a]=np.array(states)
        sets[ds]=(v,p,t)
    return sets
