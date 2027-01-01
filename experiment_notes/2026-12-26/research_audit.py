"""Audit archived gate decisions only. Run in /srv/geo/experiments."""
import sys, json, hashlib, collections
from pathlib import Path
sys.path.insert(0,'routing_20261226')
from routing import gate as g, REPORTS, load_split, hit, pct, paired, distance, sha
assert sha('bare_anchored_v3_dev_20261212/select_anchor_gate.py') == 'b461f29cf9ac833cffaec2044b47f70b3ff6b130f0f406962aa9b5f1dc335ec2'
out={}
for ds in REPORTS:
    rows,cfg,hashes=load_split(ds)
    greedy,n5,v=[g.load(hashes[k]['path']) for k in ('greedy','n5','pipeline')]
    c=collections.Counter()
    sources=collections.Counter()
    counters=collections.Counter()
    full=[]
    guarded=[]
    for r in rows:
        a=r['anchors'][cfg['anchor']]
        d=r['dist'][cfg['anchor']]
        greedy_pt=r['G']
        normal,act=g.decide(r,cfg)
        full.append(normal)
        # Be conservative near the boundary and when A=G=None.
        skip=(not a and bool(greedy_pt)) or (bool(a) and (not greedy_pt or d['dGA']<cfg['tau_m']-cfg['r']-1e-6))
        if skip:
            c['skip_name_n5']+=1
            r0=dict(r,M=None,support=0,dGM=float('inf'),dist={k:dict(z,dAM=-1.) for k,z in r['dist'].items()})
            if g.decide(r0,cfg)!=(normal,act):
                c['mismatch']+=1
        if act=='consensus_override':
            c['consensus']+=1
            i=r['id']
            cs=[x for x in n5[i]['candidates'] if g.point(x,'lat','lon')==r['M']]
            src=tuple(sorted(set(str(x.get('geocode_source')) for x in cs)))
            sources[str(src)]+=1
            if not r['g_city']: c['consensus_non_city_G']+=1
            if src==('country',): c['consensus_M_country_only']+=1
            if src==('country',) and not r['g_city']: c['both_not_city']+=1
        if act=='refine_v6b':
            counters[str(v[r['id']].get('geocode_source'))]+=1
        # Diagnostic alternative: only require the M coordinate to have city provenance.
        use=(act=='consensus_override' and not set(src).intersection(g.CITY_LEVEL))
        guarded.append(g.decide(r,dict(cfg,tau_m=0))[0] if use else normal)
    assert c['mismatch']==0
    base=hit(full,rows)
    summary=dict(n=len(rows),counts=dict(c),consensus_sources=dict(sources),level_sources=dict(counters),
                 saved_pct=round(100*c['skip_name_n5']/len(rows),3),raw=pct(base),city_M_only=paired(hit(guarded,rows),base))
    if ds!='yfcc26k':
        h5=hit([r['q5'] for r in rows],rows)
        vh=hit([r['V'] for r in rows],rows)
        import numpy as np
        d=np.array([distance(r['q5'],r['V']) for r in rows])
        named=np.array([r['named'] for r in rows])
        rr=[25,50,100,200,500,1000,20040]
        gains=np.array([np.where((d<=t)[:,None],vh,h5)-h5 for t in rr])
        summary['radii']={t:dict(net=x.sum(axis=0).tolist(),named_net=x[named].sum(axis=0).tolist()) for t,x in zip(rr,gains)}
        if ds=='im2gps3k':
            authors=[r['id'].split('_')[-1] for r in rows]
            ids=collections.Counter(authors)
            idx=np.array([int(hashlib.sha256(a.encode()).hexdigest(),16)%5 for a in authors])
            summary['groups']=len(ids)
            summary['author_macro_pp']=(100*np.average(gains,axis=1,weights=[1/ids[a] for a in authors]).mean(1)).round(4).tolist()
            summary['folds']=[]
            for j in range(5):
                train=gains[:,idx!=j].sum(1)
                k=max(range(len(rr)),key=lambda i:(train[i].sum(),train[i].min(),-rr[i]))
                summary['folds'].append(dict(n=int((idx==j).sum()),radius=rr[k],val_net=gains[k,idx==j].sum(0).tolist()))
    out[ds]=summary
    del rows,greedy,n5,v
print(json.dumps(out))
