"""One blocking SSH read of the scored endpoints. Safe to run again after a disconnection."""
import hashlib, json, os, subprocess, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
JOB=HERE.parents[1]/'yfcc26k_v4'
sys.path.insert(0,str(JOB))
import collect

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def validate(mixed,routed,base,n):
    table=collect.verify(routed,base,n)
    assert mixed['n']==n and mixed['km']==routed['km']==[1,25,200,750,2500]
    assert mixed['V3']['acc']==routed['V3']['acc']
    assert mixed['plan']==routed['plan']==sha(JOB/'plan.json')
    assert mixed['protocol']==routed['protocol']==routed['validity']['protocol']
    assert routed['validity']['rows']==n
    assert mixed['lock']==sha(HERE.parent/'locked.json')
    assert mixed['evaluator']==sha(HERE/'check_mixed.py')
    for k in ('mixed_full','mixed_no32'):
        r=mixed[k]
        assert all(len(r[key])==5 for key in ('net','acc','fixes','breaks'))
        assert r['acc']==sorted(r['acc']) and 0<=min(r['acc'])<=max(r['acc'])<=100
        assert r['net']==[f-b for f,b in zip(r['fixes'],r['breaks'])]
        assert r['net']==[round(v*n/100)-round(b*n/100) for v,b in zip(r['acc'],base)]
        assert r['strict_five']==(min(r['net'])>0)
        assert abs(r['macro']-20*sum(r['net'])/n)<1e-6
    return table

def control():
    data=json.loads((JOB/'plan.json').read_text())['yfcc4k_control']
    template=dict(n=4536,protocol='local-control',plan=sha(JOB/'plan.json'),km=data['km'],V3=data['V3'])
    data.update(template,validity={'rows':4536,'protocol':template['protocol']})
    test=dict(template,lock=sha(HERE.parent/'locked.json'),evaluator=sha(HERE/'check_mixed.py'))
    ref=json.loads((HERE.parent/'yfcc4k_audit.json').read_text())['results']
    for k in ('mixed_full','mixed_no32'):
        test[k]=dict(ref[k],strict_five=True)
    validate(test,data,[6.06261,18.783069,31.128748,50.066138,68.209877],4536)
    print('Local validation control passed')

def main():
    os.umask(0o077)
    assert __debug__
    if '--test' in sys.argv:
        return control()
    remote="""set -eu
cd /srv/geo/experiments/yfcc26k_mixed_20261227
test -f .cpu_lock
exec 8<.cpu_lock
echo "Waiting on CPU evaluation lock" >&2
flock -s 8
test "$(cat evaluator.exit)" = 0 || { tail -12 evaluator.log >&2; exit 1; }
python3 -c 'import json; print(json.dumps([json.load(open("mixed.json")), json.load(open("../yfcc26k_v4_20261226/results.json"))]))'
"""
    result=subprocess.check_output(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=10',
              '-S',str(collect.SOCKET),collect.SERVER,remote])
    mixed,routed=json.loads(result)
    table=validate(mixed,routed,collect.BASE,21423)
    for path,body in ((JOB/'results.csv',table),(JOB/'results.json',json.dumps(routed,indent=2)),
                      (HERE/'mixed_remote.json',json.dumps(mixed,indent=2))):
        tmp=path.with_suffix(path.suffix+'.tmp')
        tmp.write_text(body)
        tmp.replace(path)
    print(table,flush=True)
    for k in ('mixed_no32','mixed_full'):
        print(k,mixed[k]['net'],mixed[k]['macro'],flush=True)

if __name__=='__main__':main()

