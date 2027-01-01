"""Export only the already acquired B/C/G place hypotheses. No labels or paths."""
import gzip,hashlib,json,re
from collections import Counter
from freeze43 import ARCHIVE,LAB,sha
assert sha(ARCHIVE.read_bytes())=='923528b040f758a1534cd3dff72bf0d45be6429da35baa6e96182402f925cdf7'
with gzip.open(LAB/'.replay_cache/geo_research_dec26/replay.json.gz') as f:raw=json.load(f)
def clean(t):return re.sub(r'[^\w .-]',' ',str(t or ''))[:40].strip()
def hypotheses(r):
    places=[]
    for v in [r['B'],*r['C'],r['G']]:
        country=clean(v[2]);city=clean(v[3])
        if country or city:places.append((country.lower(),city.lower()))
    choices=Counter(places).most_common()
    if not choices:return []
    first=choices[0][0]
    second=next((x for x,n in choices if x[0] and x[0]!=first[0]),None)
    result=[first]+([second] if second else [x for x,n in choices[1:2]])
    return [', '.join(z for z in (city,co) if z) for co,city in result]
out={}
for ds in ['im2gps3k','yfcc4k']:
    out[ds]={r['id']:hypotheses(r) for r in raw[ds]['rows']}
    print(ds,len(out[ds]),Counter(map(len,out[ds].values())))
with open('hyp.json','w') as f:json.dump(out,f,sort_keys=True)
