"""Exploratory OCR resolver. Use a paid sign reply, no extra model queries."""
from data import OUT,BASE_DIR,collection,build
from cache43 import hit,geo
from analyze43 import paired
import geonamescache,unicodedata,re,json,numpy as np
from collections import defaultdict

def tokens(s):
    s=unicodedata.normalize('NFKD',s.casefold())
    s=''.join(c for c in s if not unicodedata.combining(c))
    return tuple(re.findall(r'[^\W\d_]+',s))

def index():
    table=defaultdict(list)
    for c in geonamescache.GeonamesCache().get_cities().values():
        key=tokens(c['name'])
        if len(''.join(key))>=5:
            table[key].append((c['latitude'],c['longitude']))
    return {k:x[0] for k,x in table.items() if len(x)==1}

def resolve(text,table):
    key,sep,evidence=text.partition('|')
    box=bool(re.match(r'^\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*\d+',key))
    words=tokens(evidence)
    matches={table[words[i:i+n]] for n in range(1,5) for i in range(len(words)-n+1) if words[i:i+n] in table}
    point=next(iter(matches)) if len(matches)==1 else (np.nan,np.nan)
    return point,box

def read_signs():
    raw={}
    for folder in (BASE_DIR/'specialists/cache',OUT/'cache'):
        for f in folder.glob('[0-9]*.json'):
            batch=json.loads(f.read_text())
            raw.update(zip(batch['ids'],batch['stages']['sign']['raw']))
    assert len(raw)==4000
    return raw

def run():
    data,obs,cost=collection()
    raw=read_signs();table=index()
    for offset in (108,0):
        for ds,(v,p,t) in build(data,obs,offset).items():
            z=np.load(OUT/f'{ds}_{len(v.i)}.npz')
            # All-image arm is a costed diagnostic. The fixed-path arm may
            # read only those images where the planner purchased OCR.
            for arm in ('fixed','all'):
                paid=(z['paths']=='sign').any(1) if arm=='fixed' else np.ones(len(v.i),bool)
                rows=[resolve(raw[k],table) if b else ((np.nan,np.nan),False) for k,b in zip(v.ids,paid)]
                q=np.array([a for a,_ in rows]);box=np.array([x for _,x in rows])
                valid=np.isfinite(q).all(1)
                old=z['position'] if arm=='fixed' else v.base
                supported=(geo(v.initial,q[:,None])<=200).any(1)
                preds=[np.where(a[:,None],q,old) for a in (valid,valid&box,valid&supported)]
                # Only this section uses labels or the counterfactual pool.
                h=hit(q,t.gt)
                diff=np.stack([hit(pos,t.gt)-hit(old,t.gt) for pos in preds],1)
                print(ds,len(v.i),arm,int(paid.sum()),'matches',int(valid.sum()),'box',int((valid&box).sum()),
                    '200hit',int(h[:,2].sum()),'new',(h*z['no_candidate']).sum(0).tolist(),
                    'net(all,box,supported)',diff.sum(0).tolist())
if __name__=='__main__':run()
