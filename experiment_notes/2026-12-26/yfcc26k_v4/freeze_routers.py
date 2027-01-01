"""Run locally using the earlier archived experiments. Export prediction-only forests."""
import ast, gzip, hashlib, json, sys, shutil
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn import __version__

SOURCE=Path('../offline_v4').resolve()
sys.path.insert(0,str(SOURCE))
from budget import before, suite, variant, features, Split, SEED, X, Q, sha, codehash


def bundle():
    # Keep only previously evaluated functions. No remote sklearn dependency or fitting.
    blocks=['import csv, gzip, hashlib, json, math, sys, itertools',
            'from pathlib import Path','import numpy as np','from scipy.stats import binomtest',
            'import select_anchor_gate as gate','import country_aliases as aliases']
    for name,keep in [('replay',{'sha','norm','geo','Split','scale','features','summary','uncertainty'}),
                      ('combined',{'variant'}),('budget',{'before'})]:
        text=(SOURCE/(name+'.py')).read_text()
        for item in ast.parse(text).body:
            if (getattr(item,'name',None) in keep or
                isinstance(item,ast.Assign) and not ast.get_source_segment(text,item).startswith('ROOT')):
                blocks.append(ast.get_source_segment(text,item))
    Path('engine.py').write_text('\n\n'.join(blocks)+'\n')
    for f in ('select_anchor_gate.py','country_aliases.py'):
        shutil.copyfile(SOURCE.parents[2]/'cvhci/geo_pipeline'/f,f)


def export(label,train,target):
    model=ExtraTreesRegressor(n_estimators=96,min_samples_leaf=24,max_features=.65,n_jobs=2,random_state=SEED)
    model.fit(train,target)
    data={}
    for i,tree in enumerate(model.estimators_):
        t=tree.tree_
        data[str(i)]=np.column_stack([t.children_left,t.children_right,t.feature,t.threshold,t.value[:,:,0]])
    np.savez_compressed(label+'.npz',**data)


if __name__=='__main__':
    data=json.load(gzip.open(sys.argv[1]))
    ext=json.load(gzip.open(sys.argv[2]))['fp16']
    freeze=json.load(open(SOURCE/'freeze.json'))
    cfg=json.load(open(SOURCE/'freeze2.json'))
    assert __version__=='1.7.2' and freeze['code']==codehash()
    assert cfg['code']==sha(SOURCE/'combined.py') and cfg['choices']['expanded']['X']=='X_stop_0.001'
    assert all(freeze['inputs'][ds]==src['hashes'] for ds,src in data.items())
    bundle()
    for ds in ('im2gps3k','yfcc4k'):
        assert ext[ds]['sha']==json.load(open(SOURCE/'supplement.json'))[ds]['sha_t0_fp16']
        for r in data[ds]['rows']:
            assert len(r['Q'])==5
            r['Q'].append(ext[ds]['rows'][r['id']][2:])
    dev=Split(data['im2gps3k'],'im2gps3k')
    export('v4',features(dev,X,True),dev.hit(variant(dev,True)).astype(int)-dev.hit(variant(dev,True,X)))
    export('lite',before(dev,[19]),suite(dev,[19],Q)[-1])
    from score import evaluate
    ref=evaluate(data['yfcc4k'],'yfcc4k')
    for key,base in [('V4',json.load(open(SOURCE/'yfcc4k_expanded.json'))['results']['X_stop_0.001']),
                     ('V4-Lite',json.load(open(SOURCE/'lean.json'))['yfcc4k']['results']['no_N_no_X'])]:
        print(key,ref[key]['net'],ref[key]['calls'])
        for k in ('fixes','breaks','calls','acc'):assert ref[key][k]==base[k],k
    files=['engine.py','select_anchor_gate.py','country_aliases.py','score.py','infer.py','v4.npz','lite.npz']
    plan=dict(v3=freeze['inputs']['yfcc26k'],source={name:sha(SOURCE/name) for name in
              ('freeze.json','freeze2.json','budget.py','lean.py')},files={f:sha(f) for f in files},
              development='im2gps3k',t0_dev=ext['im2gps3k']['sha'],sklearn=__version__,seed=SEED,
              threshold=0.001,success='strict net hit gain at each of 1/25/200/750/2500 km vs frozen V3',
              yfcc4k_control=ref)
    Path('plan.json').write_text(json.dumps(plan,indent=2))

