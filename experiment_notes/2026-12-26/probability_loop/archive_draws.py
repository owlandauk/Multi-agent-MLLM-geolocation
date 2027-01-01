"""Run in the completed yfcc26k V4 job directory. Stream only hashed keys and coordinates."""
import gzip, hashlib, json, sys
from pathlib import Path

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def extract():
    plan=json.loads(Path('plan.json').read_text())
    protocol=json.loads(Path('protocol.json').read_text())
    done=json.loads(Path('complete.json').read_text())
    result=json.loads(Path('results.json').read_text())
    assert result['plan']==sha('plan.json')
    assert result['protocol']==done['protocol']==sha('protocol.json')
    assert protocol['base_sha256']==plan['v3']['bare']
    assert protocol['script']==plan['files']['infer.py']==sha('infer.py')
    assert protocol['rows']==done['rows']==result['n']==21423 and protocol['n']==5
    rows={}
    for i in range(0,done['rows'],protocol['chunk']):
        chunk=json.loads(Path('chunks/%05d.json'%i).read_text())
        assert len(chunk)==min(protocol['chunk'],done['rows']-i)
        for r in chunk:
            key=hashlib.sha256(str(r['photo_id']).encode()).hexdigest()[:20]
            assert key not in rows and len(r['Q'])==5 and all(len(p)==5 for p in r['Q'])
            rows[key]=[p[:2]+[None,None,None] for p in r['Q']]
    assert len(rows)==done['rows']
    assert sum(p[0] is not None for draws in rows.values() for p in draws)==done['draws']
    return dict(plan=result['plan'],protocol=result['protocol'],base=protocol['base_sha256'],rows=rows)

if __name__=='__main__':
    data=json.dumps(extract(),allow_nan=False,separators=(',',':')).encode()
    sys.stdout.buffer.write(gzip.compress(data,mtime=0))

