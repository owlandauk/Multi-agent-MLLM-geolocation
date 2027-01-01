"""Collect the scored result once the remote writer releases its lock. No polling."""
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
SERVER='geo-gpu44'
SOCKET=Path.home()/'.ssh/geo_mux_44'
REMOTE='/srv/geo/experiments/yfcc26k_v4_20261226'
BASE=[7.020492,21.392895,34.887737,54.352798,71.558605]


def verify(obj,reference,expected_n):
    assert obj['n']==expected_n and obj['km']==[1,25,200,750,2500]
    assert obj['V3']['acc']==reference
    for name in ['V4','V4-Lite']:
        r=obj[name]
        assert len(r['net'])==5 and len(r['holm_across_ten'])==5
        assert r['net']==[a-b for a,b in zip(r['fixes'],r['breaks'])]
        assert r['strict_five']==all(v>0 for v in r['net'])
        assert 0<=r['calls']<=expected_n
        assert 0<=min(r['acc'])<=max(r['acc'])<=100 and r['acc']==sorted(r['acc'])
        for a,b,n in zip(r['acc'],reference,r['net']):
            assert round(a*expected_n/100)-round(b*expected_n/100)==n
    buf=io.StringIO()
    w=csv.writer(buf)
    w.writerow(['method','strict_5_of_5','branch','assigned_images','macro_delta_pp']+
               [f'{key}_{k}km' for key in ('acc','net','pp','holm_across_ten') for k in obj['km']])
    for name in ['V3','V4','V4-Lite']:
        r=obj[name]
        w.writerow([name,r.get('strict_five',''),r.get('branch',''),r.get('calls',''),r['macro'],
                    *r['acc'],*r['net'],*r['pp'],*r.get('holm_across_ten',['']*5)])
    return buf.getvalue()


def collect():
    # The remote job holds FD 9 for its entire life and writes run.exit before unlocking.
    cmd=(f'cd {REMOTE} && test -f .lock && exec 8<.lock && flock -s 8 && '
         'if test "$(cat run.exit)" = 0 && test -s results.json; then cat results.json; '
         'else tail -c 2000 run.log >&2; exit 1; fi')
    data=subprocess.check_output(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=10',
                                  '-S',str(SOCKET),SERVER,cmd])
    obj=json.loads(data)
    assert obj['plan']==hashlib.sha256((HERE/'plan.json').read_bytes()).hexdigest()
    assert obj['validity']['rows']==21423 and obj['protocol']==obj['validity']['protocol']
    table=verify(obj,BASE,21423)
    for name,content in [('results.csv',table.encode()),('results.json',data)]:
        path=HERE/name
        tmp=path.with_suffix(path.suffix+'.tmp')
        tmp.write_bytes(content)
        tmp.replace(path)
    print(table,flush=True)


if __name__=='__main__':
    os.umask(0o077)
    if '--test' in sys.argv:
        ref=json.loads((HERE/'plan.json').read_text())['yfcc4k_control']
        print(verify(ref,[6.06261,18.783069,31.128748,50.066138,68.209877],4536))
    else:
        collect()
