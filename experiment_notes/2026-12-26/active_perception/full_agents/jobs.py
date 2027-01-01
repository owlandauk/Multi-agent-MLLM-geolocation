"""Extend the exact pilot with only the remaining manifest rows."""
from pathlib import Path
import sys,json
OUT=Path(__file__).resolve().parent
BASE_DIR=OUT.parent
sys.path.insert(0,str(BASE_DIR/'specialists'))
import worker_agents as pilot
from inventory import sha,save
PILOT=pilot.sample
def jobs():
    b=(BASE_DIR/'manifest.json').read_bytes()
    assert sha(b)==pilot.SAMPLE
    m=json.loads(b)
    rows=[(d,m[d][j]) for j in range(2000) for d in pilot.IMAGES]
    assert rows[:216]==PILOT()
    assert len({r['id'] for _,r in rows})==4000
    assert all(max(r['wh'])>500 and 1<=len(r['hyps'])<=2 for _,r in rows)
    return rows

def verify(folder,rows):
    data=(folder/'protocol.json').read_bytes()
    spec=json.loads(data)
    assert spec['script']==sha(Path(pilot.__file__).read_bytes())
    assert spec['manifest']==pilot.SAMPLE and spec['count']==len(rows)
    end=json.loads((folder/'done.json').read_bytes())
    assert end['protocol']==sha(data) and end['rows']==len(rows)
    assert len(end['files'])==(len(rows)+23)//24
    for j in range(0,len(rows),24):
        name=f'{j:05d}.json'
        b=(folder/name).read_bytes()
        assert sha(b)==end['files'][name]
        batch=json.loads(b)
        assert batch['protocol']==end['protocol']
        assert batch['ids']==[r['id'] for _,r in rows[j:j+24]]
        assert set(batch['stages'])==set(pilot.AGENTS)
        for stage in batch['stages'].values():
            assert len(stage['raw'])==len(batch['ids']) and stage['wall_s']>0
    return {k:v for k,v in spec.items() if k!='count'}

def run():
    rows=jobs()
    spec=verify(BASE_DIR/'specialists/cache',rows[:216])
    pilot.STORE=OUT/'cache'
    pilot.sample=lambda:rows[216:]
    if not (pilot.STORE/'done.json').exists():
        pilot.main()
    assert spec==verify(pilot.STORE,rows[216:])
    save(OUT/'sealed.json',dict(pilot=216,extra=3784,total=4000,agents=pilot.AGENTS,
        manifest=pilot.SAMPLE,code=sha((OUT/'gpu.sha256').read_bytes())))
if __name__=='__main__':run()
