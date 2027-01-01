"""Run from the archive root. Drop raw text, images, identifiers and true coordinates."""
import sys,json,hashlib,gzip
from pathlib import Path
sys.path.insert(0,"routing_20261226")
from routing import REPORTS,sha
def hypotheses(s):
    try:
        h=json.JSONDecoder().raw_decode(s[s.index('{'):])[0]['hypotheses']
        return [[r['location'],float(r['confidence'])] for r in h if isinstance(r['location'],str) and 0<=float(r['confidence'])<=1]
    except (ValueError,TypeError,KeyError,AttributeError):return []

out={}
for tag,file in REPORTS.items():
    inp=json.load(open(file))['inputs']['pipeline']
    assert sha(inp['path'])==inp['sha256']
    a=json.load(open(inp['path']))
    rows=a if isinstance(a,list) else a['records']
    d={}
    for x in rows:
        key=hashlib.sha256(str(x['photo_id']).encode()).hexdigest()[:20]
        assert key not in d
        d[key]=[x.get('country_posterior') or {},hypotheses(x.get('raw_country_response')),
         hypotheses(x.get('raw_city_response')),x.get('city_name_agreement'),x.get('street_name_agreement'),
         x.get('country_steps'),x.get('city_steps'),x.get('street_steps'),x.get('pomdp_policy'),
         bool((x.get('country_retrieval_anchor') or {}).get('applied') or any(x.get(k) for k in x if k.endswith('_enhanced') or k.endswith('_retrieval_fallback')))]
    out[tag]={'rows':d,'sha':inp['sha256']}
sys.stdout.buffer.write(gzip.compress(json.dumps(out,allow_nan=False).encode(),mtime=0))
