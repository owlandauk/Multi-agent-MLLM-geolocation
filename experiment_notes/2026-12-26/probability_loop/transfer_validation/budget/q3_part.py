from q3_direct import *
from evidence import T,TEMP
from replay import gate,sha
import gzip,json
def partial():
    reader=Reader()
    path=Path('/private/tmp/geo_pomdp_budget')
    src=json.load(gzip.open(path/'q3_y26.gz'))
    ds=DS[2]
    base=reader.data[ds]
    plan=src['plan']
    assert plan['base_sha256']==base['hashes']['bare']
    assert plan['script']==sha(Path(__file__).resolve().parents[3]/'yfcc26k_v4'/'infer.py')
    assert plan['model']=='0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'
    q=src['rows']
    assert set(q)<=set(r['id'] for r in base['rows'])
    b=read(ds)
    assert np.array_equal(b.tie,[r['tie'] for r in base['rows']])
    def hits(pt,gt):
        return (gate.haversine(*pt,*gt) if pt else np.inf)<=T
    direct=np.zeros_like(b.ref)
    med=np.zeros_like(direct)
    mask=np.zeros(len(b.x),bool)
    valid=0
    for j,r in enumerate(base['rows']):
        if r['id'] not in q:continue
        mask[j]=True
        coords=[gate.point(dict(lat=p[0],lon=p[1]),'lat','lon') for p in q[r['id']]]
        assert len(coords)==6
        valid+=int(coords[0] is not None)
        direct[j]=hits(coords[0],r['gt'])
        draws=[p for p in coords[1:] if p]
        med[j]=hits(gate.medoid(draws) if draws else None,r['gt'])
    print('matched/valid',mask.sum(),valid, 'prev vs q3', (b.orig-direct)[mask].sum(0), 'vs med',(b.orig-med)[mask].sum(0))
    np.savez(path/(ds+'_q3.npz'),direct=direct,med=med,mask=mask,tie=b.tie)
if __name__=='__main__':partial()
