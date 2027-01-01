"""Observed evidence is kept separate from outcomes and labels in the analysis."""
from pathlib import Path
import sys
HERE4=Path(__file__).resolve().parent
OLD=HERE4.parent/'evidential_control'
sys.path.insert(0,str(OLD))
from matched import *
from replay import geo

def put(name,obj):
    (HERE4/name).write_text(json.dumps(obj,indent=2,allow_nan=False))
def output(name,rows):
    with open(HERE4/name,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

def make(reader,ds):
    b=load(ds)
    s=reader.split(ds)
    assert np.array_equal(b['ids'],s.ids)
    a=s.A
    v=s.d(a,V)
    g=s.d(a,G)
    assert np.array_equal(s.distcols(a,C),b['dist'])
    assert np.array_equal(g,b['geo'])
    # Masks per possible action combo (V bit 2 and X bit 1).
    # All pairs are for retrospective scoring only unless branches are revealed.
    pack={'anchor_ring':np.searchsorted([200.,750.,2500.],geo(s.P[s.i,a],s.gt)),
          'av':v,'ax':s.d(a,X),'vg':s.d(V,G),'vx':s.d(V,X),'xg':s.d(X,G),
          'v_city':s.city[:,V],'v_street':s.street[:,V],
          'vc':s.distcols(V,C),'gc':s.distcols(G,C),'xc':s.distcols(X,C),
          'cc_dist':s.D[:,C][:,:,C],'anchor_col':np.array([C.index(j) for j in a]),
          'v_score':s.top,'v_active':s.active,'v_country':s.post[:,V],
          'a_country':s.post[s.i,a],'x_country':s.post[:,X],'g_country':s.post[:,G],
          'a_hit':s.hit(a).astype('i1'),'v_hit':s.H[:,V].astype('i1'),'g_hit':s.H[:,G].astype('i1'),
          'x_hit':s.H[:,X].astype('i1'),'g_valid':s.valid(G),'g_city':s.city[:,G],
          'all_ok':s.ok[:,C],'a_valid':s.valid(a)}
    np.savez_compressed(HERE4/(ds+'_extra.npz'),**pack)
    print(ds,len(a),flush=True)

def data(ds):
    b=load(ds)
    with np.load(HERE4/(ds+'_extra.npz'),allow_pickle=False) as t:b.update(dict(t))
    return b

if __name__=='__main__':
    reader=Reader()
    for ds in [DEV]+TEST:make(reader,ds)

