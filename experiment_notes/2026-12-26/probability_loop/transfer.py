"""Evaluate the locked mixed rules when the full 26k Qwen3 outputs are available."""
import gzip, json, os, sys
from pathlib import Path
import numpy as np
from evaluate_loop import ROOT, Reader, init, meta, paired, sha, Q0, Q, X, T, summary, lock
from predict import mixed_no32, mixed_full, v3_inputs, solo7
from validation import stripped

JOB=ROOT.parent/'yfcc26k_v4'
DATASET='yfcc26k'
METHODS=(mixed_no32,mixed_full)
def attach(reader,ds,predictions):
    rows=reader.data[ds]['rows']
    assert len(set(predictions))==len(rows) and set(predictions)=={r['id'] for r in rows}
    for r in rows:
        draws=predictions[r['id']]
        assert len(draws)==5 and all(len(p)==5 for p in draws)
        r['Q']=draws
    # The old Split.hasQ flag is initially false on this split. It is not used
    # for constructing the coordinate array. There is deliberately no T0 column.
    s=reader.split(ds)
    assert s.P.shape==(len(rows),19,2)
    s.hasQ=True
    return init(s)

def check(ds,s,methods):
    reference=json.loads((ROOT/(ds+'_audit.json')).read_text())['results']
    for fn in methods:
        selected=fn(s)
        hide=[X] if fn in (solo7,mixed_no32) else []
        if s.hasQ and fn in (solo7,v3_inputs):hide+=Q
        if s.P.shape[1]>Q0:hide+=[Q0]
        assert np.array_equal(selected,fn(stripped(s,hide)))
        if fn.__name__ in reference:
            assert summary(s,selected)==reference[fn.__name__]
        print(ds,fn.__name__,'input isolation OK',flush=True)

def test(reader):
    for ds in ('im2gps3k','yfcc4k'):
        # Simulate the server payload from the archived draws. Discard all T0 columns.
        pred={r['id']:[p[:2]+[None,None,None] for p in r['Q'][:5]] for r in reader.data[ds]['rows']}
        s=attach(reader,ds,pred)
        check(ds,s,(solo7,v3_inputs,*METHODS))
    s=init(reader.split(DATASET))
    check(DATASET,s,(solo7,v3_inputs))

def run(reader,source):
    with gzip.open(source,'rt') as f:payload=json.load(f)
    plan=json.loads((JOB/'plan.json').read_text())
    assert payload['plan']==sha(JOB/'plan.json')
    assert payload['protocol']==json.loads((JOB/'results.json').read_text())['protocol']
    assert payload['base']==plan['v3']['bare']==reader.data[DATASET]['hashes']['bare']
    assert len(payload['rows'])==21423
    s=attach(reader,DATASET,payload['rows'])
    check(DATASET,s,METHODS)
    group,masks=meta(s,reader)
    out=dict(archive=sha(source),protocol=payload['protocol'],lock=sha(ROOT/'locked.json'),
             n=s.n,km=T.tolist(),V3=summary(s,s.base))
    for fn in METHODS:
        selected=fn(s)
        delta=s.hit(selected).astype(int)-s.h0
        out[fn.__name__]=dict(metrics=summary(s,selected),comparisons={
            name:paired(delta[mask],group[mask]) for name,mask in masks.items()})
    dest=ROOT/'yfcc26k_transfer.json'
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(out,indent=2,allow_nan=False))
    tmp.replace(dest)
    print(dest)

if __name__=='__main__':
    os.umask(0o077)
    assert __debug__ and json.loads((ROOT/'locked.json').read_text())==lock()
    if len(sys.argv)!=2:raise SystemExit('transfer.py --test | complete_draws.json.gz')
    if sys.argv[1]=='--test':test(Reader())
    else:run(Reader(),Path(sys.argv[1]))

