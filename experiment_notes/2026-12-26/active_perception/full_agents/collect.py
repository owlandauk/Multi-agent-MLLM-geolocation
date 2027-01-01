"""One completion check. Verify locally before accepting either archive."""
import argparse,subprocess,tarfile,io,json,tempfile,os
from pathlib import Path
from jobs import BASE_DIR,OUT,sha,jobs,verify,pilot
from collect43 import SERVER
import numpy as np
def fetch(host,archives):
    cmd=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','-S',str(Path.home()/'.ssh'/('geo_zoom_'+host)),'geo-gpu'+host]
    def ssh(args):
        return subprocess.check_output(cmd+['cd '+SERVER+' && '+args])
    s=ssh('''if test -s full_agents/evaluation.tgz && test "$(cat full_agents/eval.exit)" = 0; then
        sha256sum full_agents/evaluation.tgz full_agents/observations.tgz
    else
        echo pending
        for file in worker.exit specialists/exit full_agents/exit full_agents/eval.exit; do if test -f "$file"; then echo "$file $(cat "$file")"; fi; done
        for file in worker.log specialists/run.log full_agents/run.log full_agents/eval.log; do echo "$file"; tail -2 "$file"; done
    fi''').decode()
    if s.startswith('pending'):
        print(s)
        return False
    expected={f:v for v,f in (line.split() for line in s.strip().splitlines())}
    assert set(expected)=={'full_agents/evaluation.tgz','full_agents/observations.tgz'}
    for source in archives:
        local=BASE_DIR/source
        if local.exists() and sha(local.read_bytes())==expected[source]:blob=local.read_bytes()
        else:blob=ssh('cat '+source)
        assert sha(blob)==expected[source]
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            root=Path(tmp)
            with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as f:
                for m in f:
                    if m.isdir():continue
                    p=Path(m.name)
                    assert m.isfile() and '..' not in p.parts and not p.is_absolute()
                    if p.name.endswith('.sha256'):
                        assert p.parent==Path('full_agents')
                        assert (BASE_DIR/p).read_bytes()==f.extractfile(m).read()
                        continue
                    assert (p.parent==Path('full_agents') and p.suffix in ('.json','.npz')) or (p.parent in (Path('full_agents/cache'),Path('specialists/cache')) and p.suffix=='.json')
                    (root/p).parent.mkdir(parents=True,exist_ok=True)
                    (root/p).write_bytes(f.extractfile(m).read())
            if source.endswith('observations.tgz'):
                rows=jobs()
                assert verify(root/'specialists/cache',rows[:216])==verify(root/'full_agents/cache',rows[216:])
            else:
                for n in (1892,2000):
                    result=json.loads((root/f'full_agents/results_{n}.json').read_bytes())['datasets']
                    for ds in pilot.IMAGES:
                        with np.load(root/f'full_agents/{ds}_{n}.npz') as z,np.load(BASE_DIR/f'{ds}.npz') as x:
                            np.testing.assert_array_equal(z['ids'],x['ids'][-n:])
                            for a,r in result[ds]['results'].items():
                                assert z['hits_'+a].sum(0).tolist()==r['hits']
            for file in root.rglob('*'):
                if not file.is_file():continue
                dest=BASE_DIR/file.relative_to(root)
                dest.parent.mkdir(parents=True,exist_ok=True)
                if dest.exists():assert dest.read_bytes()==file.read_bytes(),dest
                else:file.replace(dest)
            (root/'archive').write_bytes(blob)
            (root/'archive').replace(local)
            print('verified',source,expected[source])
    return True

def show():
    for n in (1892,2000):
        data=json.loads((OUT/f'results_{n}.json').read_bytes())
        for ds,r in data['datasets'].items():
            print(ds,n,'joint',round(100*r['joint'],2),'groups',r['groups'],'gaps',r['remaining'])
            for k in ('plan','v43','base','myopic','no_zoom','no_planner','no_specialists','static','conflict','seven','eight'):
                row=r['results'][k]
                print(k,row['hits'],round(row.get('seconds',0),2),row['plan_minus']['net'],np.round(row['ci_total'],1).tolist())
            print('calls',r['results']['plan']['calls'])
            for a,x in r['agents'].items():
                print(a,x['responded'],'unique',x['unique_candidate'],'single',x['single']['net'],'replan',x['incremental']['net'])
if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('host',nargs='?',choices=('44','48'),default='44')
    arg.add_argument('--metrics-only',action='store_true')
    arg.add_argument('--local',action='store_true')
    a=arg.parse_args()
    if a.local or fetch(a.host,['full_agents/evaluation.tgz']+([] if a.metrics_only else ['full_agents/observations.tgz'])):show()
