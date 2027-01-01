"""Small fixture checks only. No simulated measurements leave the temporary directory."""
import unittest,tempfile,copy
from pathlib import Path
import analysis as m
from data import jobs,build,decode_shard,AGENTS,sha,pilot,OUT
from policy import inputs
import numpy as np,json
from inventory import save

class TestFull(unittest.TestCase):
    def test_tail(self):
        rows=jobs()[-16:]
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            save(d/'protocol.json',dict(script=sha(Path(pilot.__file__).read_bytes()),manifest=pilot.SAMPLE,count=16))
            pid=sha((d/'protocol.json').read_bytes())
            save(d/'00000.json',dict(protocol=pid,ids=[r['id'] for _,r in rows],
                 stages={a:dict(wall_s=1.,raw=['NONE']*16) for a in AGENTS}))
            save(d/'done.json',dict(protocol=pid,rows=16,files={'00000.json':sha((d/'00000.json').read_bytes())}))
            obs={}
            decode_shard(d,rows,obs)
            self.assertEqual(len(obs),16)
            self.assertEqual(obs[rows[0][1]['id']]['terrain'],(None,'abstain'))
            (d/'00000.json').write_text('{}')
            with self.assertRaises(AssertionError):decode_shard(d,rows,{})
    def test_alignment(self):
        data={};obs={}
        for _,r in jobs():
            data[r['id']]=dict(guided=[0,0],full=[0,0],cue=0)
            obs[r['id']]={a:(None,'abstain') for a in AGENTS}
            obs[r['id']]['challenge']=(r['hyps'][0],'valid')
        for offset in (108,0):
            sets=build(data,obs,offset)
            for v,p,t in sets.values():
                self.assertEqual(len(v.i),2000-offset)
                self.assertEqual(p.views['names'].shape,(2000-offset,5,2))
    def test_pipeline(self):
        sets,cost=inputs(False)
        for v,p,t in sets.values():
            t.status={}
            for a in AGENTS:
                cost[a]=.95
                p.views[a]=v.initial[:,1:2].copy()
                t.status[a]=np.full(len(v.i),'valid')
        (v,p,t),(w,h,_)=sets.values()
        np.testing.assert_array_equal(m.defaults(w,h,v),m.guard_memory(w,h,v))
        reduced=tuple(a for a in m.ALL if a!='road')
        prior=m.forecast(w,h,v,m.ALL)
        partial=m.restrict(prior,['road'])
        for a,b in m.forecast(w,h,v,reduced).items():
            np.testing.assert_allclose(b,partial[a])
        with tempfile.TemporaryDirectory() as tmp:
            m.OUT=Path(tmp)
            try:
                result=m.evaluate('im2gps3k',sets,cost)
                json.dumps(result,allow_nan=False)
                plans=result['results']
                self.assertFalse('zoom' in plans['no_zoom']['calls'])
                for a in AGENTS:
                    self.assertFalse(a in plans['without_'+a]['calls'])
                    self.assertFalse(a in plans['no_specialists']['calls'])
                self.assertAlmostEqual(plans['static']['seconds'],plans['plan']['seconds'])
            finally:m.OUT=OUT
if __name__=='__main__':unittest.main()
