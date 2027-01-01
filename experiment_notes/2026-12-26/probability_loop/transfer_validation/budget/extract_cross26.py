"""Read the completed prediction chunks in protocol order. No image content or labels."""
from pathlib import Path
import gzip, hashlib, json, sys

root=Path('yfcc26k_v4_20261226')
rows={}
for start in range(0,21423,12):
    batch=json.loads((root/'chunks'/f'{start:05}.json').read_text())
    assert len(batch)==min(12,21423-start)
    for r in batch:
        key=hashlib.sha256(str(r['photo_id']).encode()).hexdigest()[:20]
        assert key not in rows and len(r['Q'])==5
        rows[key]=[r['T0'][:2]]+[v[:2] for v in r['Q']]
data=dict(plan=json.loads((root/'protocol.json').read_text()),rows=rows)
sys.stdout.buffer.write(gzip.compress(json.dumps(data,allow_nan=False).encode(),mtime=0))
