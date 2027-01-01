"""Bundle the same inference functions for CPU execution after the remote V4 writer exits."""
from pathlib import Path
import ast, hashlib, json
root=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
dest=root/'completion'
dest.mkdir(exist_ok=True)
job=root.parent/'yfcc26k_v4'
plan=json.loads((job/'plan.json').read_text())
locked=json.loads((root/'locked.json').read_text())
sources={'evidence.py':['mean_valid','init','best','mbr'],
         'fusion.py':['medfast','ratio','fuse','combine','groups_for','global_vote'],
         'predict.py':['mixed_no32','mixed_full']}
header="""from pathlib import Path
import os, json, sys, hashlib
HERE=Path(__file__).resolve().parent
JOB=HERE.parent/'yfcc26k_v4_20261226'
if '--control' in sys.argv:JOB=HERE.parents[1]/'yfcc26k_v4'
sys.path.insert(0,str(JOB))
import score
from engine import Split, B,C,N,G,V,X,Q,T,gate,scale,np,summary
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
"""
lines=[header,'PLAN_HASH='+repr(sha(job/'plan.json')),'LOCK='+repr(sha(root/'locked.json'))]
for fname,names in sources.items():
    text=(root/fname).read_text()
    if fname in locked['code']:assert sha(root/fname)==locked['code'][fname]
    defs={node.name:ast.get_source_segment(text,node) for node in ast.parse(text).body if isinstance(node,ast.FunctionDef)}
    lines.extend(defs[name] for name in names)
lines.append((dest/'evaluate.inc').read_text())
(dest/'check_mixed.py').write_text('\n\n'.join(lines))
print(sha(dest/'check_mixed.py'))

