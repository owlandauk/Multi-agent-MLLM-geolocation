"""Training-free geolocation, follow-up using only previously observed 7B outputs."""
from pathlib import Path
import sys, json, csv, gzip, hashlib, gc, copy
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import numpy as np
from evaluate_loop import Reader, DEV, TEST, init, meta, paired, lock, T, C, G, V, B, N, X, Q, ROOT, sha, gate
from sequential import state,sensor

def prior_and_score(s):
    # No learned parameters. The only possible inputs are C (including B) and G.
    a=s.A
    city=s.city[:,G] & s.valid(G)
    g=s.d(G,a)
    b=np.where(city & (g<=500.),G,a)
    b=np.where(~s.valid(a) & s.valid(G),G,b)
    d=s.distcols(b,C)
    def mass(r):
        return np.where(d<1e5,1/(1+(d/r)**2),0).mean(axis=1)
    # A hierarchy can improve a rough local estimate when it can identify the scene.
    # Measure direct support near the current output using two decision radii.
    local=(mass(25)+mass(200))/2
    # Alternative where already nearly identical coordinates reduce the priority.
    room=local*(1-mass(1))
    tight=-np.minimum(s.distcols(a,C),20040.).mean(axis=1)
    return b,dict(local=local,room=room,tight=tight,dispersed=-tight,city=city.astype(float),
                  city_local=local+2*city,coarse=mass(750))

def refine(s,b):
    # Local hierarchy overrides. Treat broken anchors separately. No N, X, Q access.
    nearby=(s.d(V,G)<=100)&s.city[:,G] | (s.supports(V,C,100)>=2)
    rad=np.where(nearby&s.street[:,V],500.,200.)
    return np.where((s.d(V,s.A)<=rad)&s.valid(V),V,b)

def offline(s,mask):
    # Hide every withheld hierarchy from the distance matrix and from validity flags.
    t=copy.copy(s)
    t.D=s.D.copy()
    t.ok=s.ok.copy()
    t.street=s.street.copy()
    t.city=s.city.copy()
    t.D[~mask,V,:]=t.D[~mask,:,V]=1e6
    t.ok[~mask,V]=t.street[~mask,V]=t.city[~mask,V]=False
    return t

def validate(s,b,score,z):
    from validation import stripped
    hide=[X,*N]+([*Q,19] if s.hasQ else [])
    blocked=stripped(s,[V,*hide])
    b0,score0=prior_and_score(blocked)
    assert np.array_equal(b0,b)
    for k in score:
        assert np.array_equal(score[k],score0[k])
    assert np.array_equal(z,refine(stripped(s,hide),b))
    mask=rank(score['local'],.5,s.tie)
    assert np.array_equal(refine(offline(s,mask),b),np.where(mask,z,b))
    for j in (b,z):
        raw=gate.hit_vectors([tuple(s.P[i,k]) if s.ok[i,k] else None for i,k in enumerate(j)],
                             [{'gt':p} for p in s.gt])
        assert np.array_equal(np.array([raw[t] for t in T]).T,s.hit(j))

def rank(score,budget,tie):
    # ID digest is used exclusively to break exact ties in this batch.
    mask=np.zeros(len(score),bool)
    mask[np.lexsort((tie,-score))[:round(budget*len(score))]]=True
    return mask

def pp(x):return float(x.mean()*100)
def by_radius(x):return (x.mean(axis=0)*100).round(6).tolist()
def interval(delta,owner):
    # Conditional on observed policy and cutoff, resampling whole photographers.
    g=np.unique(owner,return_inverse=True)[1]
    obs=np.bincount(g,weights=delta.mean(1))
    n=np.bincount(g)
    rng=np.random.default_rng(20261227)
    boot=[]
    for _ in range(50):
        ix=rng.integers(len(n),size=(100,len(n)))
        boot.extend(100*obs[ix].sum(1)/n[ix].sum(1))
    return np.percentile(boot,[2.5,97.5]).round(5).tolist()

def evaluate(s,reader):
    group,masks=meta(s,reader)
    b,score=prior_and_score(s)
    z=refine(s,b)
    validate(s,b,score,z)
    log={}
    rows=[]
    for subset,subset_rows in masks.items():
        low=s.hit(b)[subset_rows].astype(int)
        high=s.hit(z)[subset_rows].astype(int)
        v3=s.h0[subset_rows].astype(int)
        baseline=s.hit(np.full(s.n,B))[subset_rows].astype(int)
        delta=high-low
        owner=group[subset_rows]
        log[subset]=dict(n=len(low),cheap=by_radius(low),always=by_radius(high),
            hierarchy_gain=pp(delta),accuracy_v3=by_radius(v3),accuracy_direct=by_radius(baseline),policy={})
        for budget in (.10,.25,.50,.75,.90):
            for name,key in score.items():
                choose=rank(key[subset_rows],budget,s.tie[subset_rows])
                got=low+delta*choose[:,None]
                count=int(choose.sum())
                rand=low+choose.mean()*delta
                row=dict(dataset=s.tag,sample=subset,n=len(low),policy=name,
                         budget=int(budget*100),calls=count,vs_random=pp(got-rand),
                         vs_always=pp(got-high),vs_never=pp(got-low),
                         vs_v3=pp(got-v3),vs_direct=pp(got-baseline),
                         captured=pp(got-low)/pp(delta) if pp(delta) else None)
                for k,v in [('accuracy',got),('delta_v3',got-v3),('delta_random',got-rand)]:
                    row.update({f'{k}_{t}':x for t,x in zip(T,by_radius(v))})
                rows.append(row)
                if name=='local' and budget in (.5,.75):
                    contrast={'random':interval(got-rand,owner)}
                    for key2,parent in [('always',high),('never',low),('V3',v3),('direct',baseline)]:
                        contrast[key2]=paired(got-parent,owner)
                    log[subset]['policy'][int(100*budget)]=contrast
    with gzip.open(HERE/f'{s.tag}_decision.csv.gz','wt') as f:
        w=csv.writer(f)
        w.writerow(['hashed_id','hashed_group','local','tie','cheap','full','V3','direct'])
        for i in s.i:
            w.writerow([s.ids[i],group[i],score['local'][i],s.tie[i],
                *[''.join(map(str,h.astype(int))) for h in (s.H[i,b[i]],s.H[i,z[i]],s.h0[i],s.H[i,B])]])
    return log,rows

def write_csv(name,rows):
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def record():
    return dict(preceding_lock=sha(ROOT/'locked.json'),code=sha(Path(__file__)),
        main='local, top 50%, vs exact uniform allocation of the same number of hierarchy calls',
        secondary='75%, vs always and never. Direct and V3 are unmatched-budget reference points.',
        limitations='All archives were examined earlier. This is exploratory. The ranking is fixed before scoring.',
        score='Half of the mean kernel support at 25 and 200km from six direct outputs, summed across radii.',
        action='7B hierarchy. Inputs before routing are six direct outputs and one greedy name.',
        seed=20261227)

if __name__=='__main__':
    dest=HERE/'routing_lock.json'
    if sys.argv[1:] == ['freeze']:
        with dest.open('x') as out:json.dump(record(),out,indent=2)
        sys.exit(0)
    assert __debug__ and json.loads(dest.read_text())==record()
    assert json.loads((ROOT/'locked.json').read_text())==lock()
    reader=Reader()
    values={}
    table=[]
    for ds in [DEV]+TEST:
        s=init(reader.split(ds))
        values[ds],rows=evaluate(s,reader)
        table.extend(rows)
        print(ds,values[ds]['all']['hierarchy_gain'],flush=True)
        for r in rows:
            if r['sample']=='all' and r['budget']==50:
                print(r['policy'],*[round(r[k],4) for k in ('vs_random','vs_always','vs_v3','captured')],flush=True)
        del s
        gc.collect()
    write_csv('hierarchy.csv',table)
    (HERE/'hierarchy.json').write_text(json.dumps(values,indent=2,allow_nan=False))

