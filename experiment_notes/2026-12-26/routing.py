"""Run from the shared experiments directory. No GPU, geocoding or API calls."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

DEV = Path('bare_anchored_v3_dev_20261212')
Q3 = Path('qwen3vl8b_20261220')
REPORTS = {
    'im2gps3k': DEV / 'dev_apply_v3.json',
    'yfcc4k': Path('yfcc4k_nominatim_remap_20261214/nom_rep_v3.json'),
    'yfcc26k': Path('yfcc26k_bare_anchored_v2_test_20261211/rep_v3.json'),
}
sys.path.insert(0, str(DEV.resolve()))
import select_anchor_gate as gate

T = gate.THRESHOLDS
BUDGETS = [25, 50, 75]
RADII = [25, 50, 100, 200, 500, 1000, 20040]
SIGNALS = ['tight', 'dispersed', 'named_first', 'blank_first', 'named_tight', 'blank_dispersed']
SEED = 26012026


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def distance(a, b):
    return gate.haversine(*a, *b) if a and b else math.inf


def load_split(ds):
    report = json.loads(REPORTS[ds].read_text())
    assert report['rule_sha256'] == sha(DEV / 'frozen_rule_v3.json')
    src = {}
    manifest = {}
    def add(name, path, digest=None):
        actual = sha(path)
        if digest:
            assert digest == actual, name
        manifest[name] = dict(path=str(path), sha256=actual)
        src[name] = gate.load(path)
    for name, info in report['inputs'].items():
        add(name, info['path'], info['sha256'])
    if ds != 'yfcc26k':
        add('direct', Q3 / f'{ds}_navig_q3vl8b_n5.json')
        add('names', Q3 / f'{ds}_georeasoner_greedy_raw.json')
    assert len(src['bare']) == report['n']
    for name, records in src.items():
        assert records.keys() == src['bare'].keys(), name
        for pid, row in records.items():
            assert row.get('error') is None, (name, pid)
            assert all(abs(src['bare'][pid][k] - row[k]) < 1e-6 for k in ('gt_lat','gt_lon'))
            if name in ('names','direct'):
                assert len(row['samples']) == (1 if name == 'names' else 5)
    rule = report['rule']
    assert rule['min_support'] == gate.MIN_SUPPORT and rule['x_agree_km'] == gate.X_AGREE
    assert set(rule['city_level_sources']) == gate.CITY_LEVEL
    cfg = rule['cfg']
    rows = gate.prepare(src, cfg['r'], src['coord_n5'], src['b32'])
    if ds != 'yfcc26k':
        for row in rows:
            i = row['id']
            raw = src['names'][i]['samples'][0]
            row['named'] = bool(raw['country'] or raw['city'])
            cand = src['direct'][i]['candidates']
            assert len(cand) == 5
            for n in (3, 5):
                pts = [p for c in cand[:n] if (p := gate.point(c,'lat','lon'))]
                m = gate.medoid(pts) if pts else None
                row[f'q{n}'] = m
                row[f'spread{n}'] = (sum(distance(p, m) for p in pts) + (n-len(pts))*20040)/n
    return rows, cfg, manifest


def hit(points, rows):
    return (np.asarray([distance(p, r['gt']) for p,r in zip(points, rows)])[:,None] <= T).astype(int)


def pct(h):
    return (100*h.mean(axis=0)).round(5).tolist()


def paired(h, base):
    fixes = ((h-base)==1).sum(axis=0).tolist()
    breaks = ((h-base)==-1).sum(axis=0).tolist()
    return dict(acc=pct(h),delta=pct(h-base),fixes=fixes,breaks=breaks,
                p=[gate.mcnemar_p(f,b) for f,b in zip(fixes,breaks)])


def compare(baseline, full, mask):
    # Under a uniform draw of exactly k images, group images by their net gain
    # across five thresholds. Sample counts rather than materializing 20,000 masks.
    chosen = np.where(mask[:,None], full, baseline)
    n, k = len(mask), int(mask.sum())
    values = (full-baseline).sum(axis=1)
    rng = np.random.default_rng(SEED)
    counts = np.bincount(values + len(T), minlength=2*len(T)+1)
    trials = rng.multivariate_hypergeometric(counts,k,size=20000) @ np.arange(-len(T),len(T)+1)
    actual = int(values[mask].sum())
    expected = baseline + k/n*(full-baseline)
    return dict(calls=k,rate=k/n,**paired(chosen,baseline),vs_full=paired(chosen,full),
                random_expected=pct(expected),macro_pp_vs_random=float((chosen-expected).mean()*100),
                p_random_one_sided=float((1+(trials>=actual).sum())/(1+len(trials))))


def masks(rows, n=5):
    spread = np.array([r[f'spread{n}'] for r in rows])
    named = np.array([r['named'] for r in rows], dtype=int)
    tie = np.array([hashlib.sha256(('routing-1/'+r['id']).encode()).hexdigest() for r in rows])
    orders = dict(tight=(spread,),dispersed=(-spread,),named_first=(-named,),blank_first=(named,),
                  named_tight=(spread,-named), blank_dispersed=(-spread,named))
    for signal, keys in orders.items():
        if n == 3 and signal not in ('tight', 'dispersed'):
            continue
        order = np.lexsort((tie,*keys))
        for budget in BUDGETS:
            mask = np.zeros(len(rows), dtype=bool)
            mask[order[:round(budget*len(rows)/100)]] = True
            yield f'{signal}_{budget}', mask


def lazy_v3(rows, cfg):
    # V3 can only read X after the consensus branch and before V for a possible far override.
    assert cfg['anchor']=='medoid6' and cfg['tau_b'] and cfg['tau_x']
    cheap = dict(cfg,tau_x=0,tau_b=0)
    full = [gate.decide(r,cfg) for r in rows]
    low = [gate.decide(r,cheap) for r in rows]
    needed = []
    for r, (_, action) in zip(rows,low):
        far_possible = r['g_city'] and r['G'] is not None and r['dist']['medoid6']['dGA'] > cfg['tau_x']
        needed.append(bool(r['anchors']['medoid6'] and action != 'consensus_override'
                           and (action != 'refine_v6b' or far_possible)))
    assert all(call or a==b for call,a,b in zip(needed,full,low))
    a = hit([x[0] for x in low],rows)
    b = hit([x[0] for x in full],rows)
    return dict(full=paired(b,a),no32=pct(a),exact_calls=sum(needed),saved=len(rows)-sum(needed),
                # All decisions at this point depend only on pre-32B quantities.
                refinements=sum(x[1]=='refine_b32' for x in full),far=sum(x[1]=='far_override' for x in full))


def evaluate(ds, frozen=None):
    rows,cfg,manifest=load_split(ds)
    result = dict(n=len(rows),inputs=manifest,lazy_v3=lazy_v3(rows,cfg))
    if ds == 'yfcc26k':
        return result
    h5 = hit([r['q5'] for r in rows],rows)
    h3 = hit([r['q3'] for r in rows],rows)
    result.update(medoid5=pct(h5),medoid3=pct(h3),adaptive_sampling={
        key:compare(h3,h5,mask) for key,mask in masks(rows,3)})
    named = np.array([r['named'] for r in rows])
    result['named_n']=int(named.sum())
    all_masks=dict(masks(rows))
    all_masks.update(named_only=named,blank_only=~named)
    result['routes']={}
    for expert in ('V','X'):
        # V: cached 7B hierarchy. X: cached 32B direct point. Never rank with expert output.
        d = np.array([distance(r['q5'],r[expert]) for r in rows])
        expert_h = hit([r[expert] for r in rows],rows)
        grid={}
        if frozen is None:
            for radius in RADII:
                dif = np.where((d<=radius)[:,None],expert_h,h5)-h5
                grid[radius]=dif.sum(axis=0).tolist()
            radius=max(grid,key=lambda k:(sum(grid[k]),min(grid[k]),-k))
        else:
            radius=frozen[expert]['radius']
        full = np.where((d<=radius)[:,None],expert_h,h5)
        sims={key:compare(h5,full,mask) for key,mask in all_masks.items()}
        if frozen is None:
            primary=max([s+'_50' for s in SIGNALS],key=lambda key:sims[key]['macro_pp_vs_random'])
        else:
            primary=frozen[expert]['primary']
        result['routes'][expert]=dict(radius=radius,primary=primary,full=paired(full,h5),
                                       results=sims,dev_grid=grid)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage', choices=['dev','apply'])
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True)
    lock=args.out/'policy.json'
    if args.stage=='dev':
        dev=evaluate('im2gps3k')
        policy={k:dict(radius=v['radius'],primary=v['primary']) for k,v in dev['routes'].items()}
        plan=dict(policy=policy,source=sha(__file__),gate=sha(DEV/'select_anchor_gate.py'),
                  dev=dev['inputs'],metric='mean accuracy at 1/25/200/750/2500 km',seed=SEED)
        if lock.exists():
            assert json.loads(lock.read_text())==plan
        else:
            lock.write_text(json.dumps(plan,indent=2))
        outputs={'im2gps3k':dev}
    else:
        plan=json.loads(lock.read_text())
        assert plan['source']==sha(__file__) and plan['gate']==sha(DEV/'select_anchor_gate.py')
        outputs={ds:evaluate(ds,plan['policy']) for ds in ('yfcc4k','yfcc26k')}
    for ds,out in outputs.items():
        out['policy_sha256']=sha(lock)
        (args.out/(ds+'.json')).write_text(json.dumps(out,indent=2,allow_nan=False))
        print(ds,out.get('medoid5'),out['lazy_v3'])
        for k,r in out.get('routes',{}).items():
            print(k,r['radius'],r['primary'],r['full']['acc'],r['results'][r['primary']]['acc'])


if __name__=='__main__':
    main()
