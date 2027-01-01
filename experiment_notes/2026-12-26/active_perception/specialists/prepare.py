"""Only paid 7B branches, no truth, references or model scores."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from freeze43 import ARCHIVE,sha
from worker_agents import sample,HERE
import numpy as np
import re,gzip,json,zipfile
def clean(t):return re.sub(r'[^\w .-]',' ',str(t or ''))[:40].strip().lower()
def named(x):return ', '.join(filter(None,[clean(x[3]),clean(x[2])]))
def coord(x):
    return x[:2] if x and all(v is not None for v in x[:2]) else [np.nan]*2
def expert(x):
    if not x or not str(x[4]).startswith(('street_', 'city_')):return [np.nan]*2
    return coord(x)
def main():
    assert sha(ARCHIVE.read_bytes())=='923528b040f758a1534cd3dff72bf0d45be6429da35baa6e96182402f925cdf7'
    with zipfile.ZipFile(ARCHIVE) as z:
        raw=json.loads(gzip.decompress(z.read(next(k for k in z.namelist() if k.endswith('/replay.json.gz')))))
    for ds in ('im2gps3k','yfcc4k'):
        index={r['id']:r for r in raw[ds]['rows']}
        rows=[r for d,r in sample() if ds==d]
        paid=[];codes=[]
        for r in rows:
            x=index[r['id']]
            assert len(x['N'])==5
            paid.append([expert(q) for q in x['N']]+[expert(x['V'])])
            names=[named(q) for q in [x['B'],*x['C'],x['G']]]
            codes.append([names.index(h) for h in r['hyps']]+[-1]*(2-len(r['hyps'])))
        np.savez_compressed(HERE/(ds+'_paid.npz'),ids=[r['id'] for r in rows],paid=paid,codes=codes)
if __name__=='__main__':main()
