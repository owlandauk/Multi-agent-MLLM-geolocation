"""Bare-anchored gate: start from the bare model's DIRECT coordinate and only move
when GT-free evidence says so. Most images stay on the bare point by construction;
the rule is selected on a dev set and frozen (sha256) before the test set.

Points per image (all GT-free):
  B  bare direct coordinate (navig prompt, model outputs lat/lon)      -- anchor
  V  v6b hierarchical descent point                                    -- fine refiner
  G  greedy name->geocode point (+ geocode_source)                     -- fine refiner
  M  medoid of N sampled name->geocode points (+ support within r)    -- coarse vote

Rule (cfg = tau_v, tau_g, tau_m, r):
  0. anchor A = B (v1) or medoid(B + N sampled direct coords) (v2, --coord_n5)
  1. A invalid             -> G if valid else M (if any) else invalid
  2. consensus override    -> if tau_m and support(M) >= 3 and d(B,M) > tau_m and
                              d(G,M) <= r: use M      (B is an outlier vs 6 other votes)
  3. fine refine (V)       -> elif tau_v and d(V,B) <= tau_v: use V
  4. fine refine (G)       -> elif tau_g and G is city-level and d(G,B) <= tau_g: use G
  5. otherwise             -> B

Selection (dev only): maximise the WORST per-threshold hit delta vs B (robust
"never below bare"), tie-break by summed delta, then by simplicity.

  python select_anchor_gate.py --phase select --bare ... --greedy ... --n5 ... --pipeline ... \
      --out_rule rule.json --out_report dev_report.json
  python select_anchor_gate.py --phase apply --rule rule.json --bare ... --greedy ... --n5 ... \
      --pipeline ... --out_report test_report.json [--out_records test_records.json]
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

THRESHOLDS = [1, 25, 200, 750, 2500]
GRID = {
    'tau_v': [0, 25, 50, 100, 200, 500, 1000],
    'tau_g': [0, 25, 50, 100, 200, 500],
    'tau_m': [0, 750, 1000, 2000],
    'r': [750],
}
CITY_LEVEL = {'city_country_qualified', 'city_bare'}
MIN_SUPPORT = 3
SOURCES = ('bare', 'greedy', 'n5', 'pipeline')


def haversine(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin(math.radians(lat2 - lat1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0 * math.asin(math.sqrt(min(1.0, a)))


def point(rec, la='pred_lat', lo='pred_lon'):
    lat, lon = rec.get(la), rec.get(lo)
    if not isinstance(lat, (int, float)) or not isinstance(lon, (int, float)):
        return None
    if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    return float(lat), float(lon)


def load(path):
    d = json.loads(Path(path).read_text())
    recs = d['records'] if isinstance(d, dict) else d
    out = {str(r['photo_id']): r for r in recs}
    if len(out) != len(recs):
        raise ValueError(f'duplicate photo IDs in {path}')
    return out


def medoid(points):
    best, best_s = points[0], math.inf
    for p in points:
        s = sum(haversine(*p, *q) for q in points)
        if s < best_s:
            best, best_s = p, s
    return best


def prepare(src, radius, coord=None):
    """coord: optional {photo_id: record with candidates [{lat, lon}]} of N sampled DIRECT
    coordinates from the bare prompt; enables anchor 'medoid6' = medoid(bare + samples)."""
    bare = src['bare']
    ids = sorted(bare)
    for name in SOURCES[1:]:
        if set(src[name]) != set(ids):
            raise ValueError(f'ID set mismatch: {name} (missing {len(set(ids) - set(src[name]))}, '
                             f'extra {len(set(src[name]) - set(ids))})')
    rows = []
    for pid in ids:
        b = bare[pid]
        gt = (b['gt_lat'], b['gt_lon'])
        for name in SOURCES[1:]:
            o = src[name][pid]
            if abs(o['gt_lat'] - gt[0]) > 1e-6 or abs(o['gt_lon'] - gt[1]) > 1e-6:
                raise ValueError(f'GT mismatch in {name} for {pid}')
        g = src['greedy'][pid]
        B, G, V = point(b), point(g), point(src['pipeline'][pid])
        pts = [p for p in (point(c, 'lat', 'lon') for c in src['n5'][pid].get('candidates') or []) if p]
        M = medoid(pts) if pts else None
        anchors = {'bare': B}
        if coord is not None:
            if pid not in coord or coord[pid].get('error') is not None:
                raise ValueError(f'coord_n5 missing or failed for {pid}')
            cps = [p for p in [B] + [point(c, 'lat', 'lon') for c in coord[pid].get('candidates') or []] if p]
            anchors['medoid6'] = medoid(cps) if cps else None
        dist = {}
        for name, A in anchors.items():
            dist[name] = {
                'dVA': haversine(*V, *A) if V and A else math.inf,
                'dGA': haversine(*G, *A) if G and A else math.inf,
                'dAM': haversine(*A, *M) if A and M else -1.0,
            }
        rows.append({
            'id': pid, 'gt': gt, 'B': B, 'G': G, 'V': V, 'M': M, 'anchors': anchors, 'dist': dist,
            'g_city': g.get('geocode_source') in CITY_LEVEL,
            'support': sum(haversine(*p, *M) <= radius for p in pts) if M else 0,
            'dGM': haversine(*G, *M) if G and M else math.inf,
        })
    return rows


def decide(row, cfg):
    name = cfg.get('anchor', 'bare')          # v1 rules carry no 'anchor' -> bare
    A, d = row['anchors'][name], row['dist'][name]
    G, M, V = row['G'], row['M'], row['V']
    if A is None:
        if G:
            return G, 'anchor_invalid_greedy'
        return (M, 'anchor_invalid_medoid') if M else (None, 'invalid')
    if (cfg['tau_m'] and row['support'] >= MIN_SUPPORT and d['dAM'] > cfg['tau_m']
            and row['dGM'] <= cfg['r']):
        return M, 'consensus_override'
    if cfg['tau_v'] and d['dVA'] <= cfg['tau_v']:
        return V, 'refine_v6b'
    if cfg['tau_g'] and row['g_city'] and d['dGA'] <= cfg['tau_g']:
        return G, 'refine_greedy'
    return A, 'anchor_' + name


def hit_vectors(points_, rows):
    dist = [haversine(*r['gt'], *p) if p else math.inf for p, r in zip(points_, rows)]
    return {t: [d <= t for d in dist] for t in THRESHOLDS}


def mcnemar_p(f, b):
    n = f + b
    if n == 0:
        return 1.0
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2)
            for i in range(min(f, b) + 1)]
    mx = max(logs)
    return min(1.0, 2 * math.exp(mx) * sum(math.exp(x - mx) for x in logs))


def evaluate(rows, cfg, base_hits):
    decisions = [decide(r, cfg) for r in rows]
    h = hit_vectors([p for p, _ in decisions], rows)
    n = len(rows)
    per_t = {}
    for t in THRESHOLDS:
        f = sum(x and not y for x, y in zip(h[t], base_hits[t]))
        b = sum(y and not x for x, y in zip(h[t], base_hits[t]))
        per_t[str(t)] = {'acc': sum(h[t]) / n * 100, 'bare_acc': sum(base_hits[t]) / n * 100,
                         'fixes': f, 'breaks': b, 'delta_hits': f - b,
                         'delta_pp': (f - b) / n * 100, 'mcnemar_p': mcnemar_p(f, b)}
    actions = {}
    for _, a in decisions:
        actions[a] = actions.get(a, 0) + 1
    return per_t, actions, decisions


def score(per_t, cfg):
    deltas = [per_t[str(t)]['delta_hits'] for t in THRESHOLDS]
    simplicity = -sum(1 for k in ('tau_v', 'tau_g', 'tau_m') if cfg[k]) - (cfg.get('anchor', 'bare') != 'bare')
    return (min(deltas), sum(deltas), simplicity)


def fmt(per_t):
    return ' '.join(f'@{t}:{per_t[str(t)]["delta_pp"]:+.2f}' for t in THRESHOLDS)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--phase', choices=['select', 'apply'], required=True)
    for k in SOURCES:
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--coord_n5', help='N sampled direct coordinates from the bare prompt (enables anchor medoid6)')
    ap.add_argument('--rule', help='frozen rule JSON (apply)')
    ap.add_argument('--out_rule', help='where to freeze the selected rule (select)')
    ap.add_argument('--out_report', required=True)
    ap.add_argument('--out_records')
    args = ap.parse_args()

    src = {k: load(getattr(args, k)) for k in SOURCES}
    used = list(SOURCES) + (['coord_n5'] if args.coord_n5 else [])
    inputs = {k: {'path': str(getattr(args, k)),
                  'sha256': hashlib.sha256(Path(getattr(args, k)).read_bytes()).hexdigest()} for k in used}
    coord = load(args.coord_n5) if args.coord_n5 else None
    grid = dict(GRID, anchor=['bare', 'medoid6'] if coord is not None else ['bare'])

    if args.phase == 'select':
        if not args.out_rule:
            ap.error('--out_rule is required for select')
        rows = prepare(src, GRID['r'][0], coord)
        base = hit_vectors([r['B'] for r in rows], rows)
        results = []
        for values in itertools.product(*grid.values()):
            cfg = dict(zip(grid, values))
            per_t, actions, _ = evaluate(rows, cfg, base)
            results.append({'cfg': cfg, 'score': score(per_t, cfg), 'per_t': per_t, 'actions': actions})
        results.sort(key=lambda x: x['score'], reverse=True)
        best = results[0]
        rule = {'rule': 'bare_anchored_gate_v2' if coord is not None else 'bare_anchored_gate_v1', 'cfg': best['cfg'], 'min_support': MIN_SUPPORT,
                'city_level_sources': sorted(CITY_LEVEL), 'selected_on': inputs, 'n_dev': len(rows),
                'selection': 'max(min_t delta_hits), then sum, then simplicity',
                'dev_result': best['per_t'], 'dev_actions': best['actions']}
        Path(args.out_rule).write_text(json.dumps(rule, indent=2))
        rule_sha = hashlib.sha256(Path(args.out_rule).read_bytes()).hexdigest()
        Path(args.out_report).write_text(json.dumps({'n': len(rows), 'rule_sha256': rule_sha,
                                                     'top': results[:25]}, indent=2))
        print(f'dev n={len(rows)}  rule frozen -> {args.out_rule}  sha256={rule_sha}')
        print('bare acc:', ' '.join(f'@{t}:{best["per_t"][str(t)]["bare_acc"]:.2f}' for t in THRESHOLDS))
        print('top configs  (min_delta_hits, sum_delta_hits, simplicity)  delta_pp:')
        for r in results[:12]:
            print(f'  {r["cfg"]}  {r["score"]}  {fmt(r["per_t"])}  {r["actions"]}')
    else:
        if not args.rule:
            ap.error('--rule is required for apply')
        rule = json.loads(Path(args.rule).read_text())
        rule_sha = hashlib.sha256(Path(args.rule).read_bytes()).hexdigest()
        cfg = rule['cfg']
        if cfg.get('anchor', 'bare') != 'bare' and coord is None:
            ap.error('this rule needs --coord_n5')
        rows = prepare(src, cfg['r'], coord)
        base = hit_vectors([r['B'] for r in rows], rows)
        per_t, actions, decisions = evaluate(rows, cfg, base)
        Path(args.out_report).write_text(json.dumps({'rule_sha256': rule_sha, 'rule': rule, 'inputs': inputs,
                                                     'n': len(rows), 'per_t': per_t, 'actions': actions}, indent=2))
        if args.out_records:
            recs = [{'photo_id': r['id'], 'gt_lat': r['gt'][0], 'gt_lon': r['gt'][1],
                     'pred_lat': p[0] if p else None, 'pred_lon': p[1] if p else None, 'action': a}
                    for r, (p, a) in zip(rows, decisions)]
            Path(args.out_records).write_text(json.dumps({'records': recs}))
        print(f'apply n={len(rows)} rule sha256={rule_sha} cfg={cfg}')
        print('actions:', actions)
        for t in THRESHOLDS:
            s = per_t[str(t)]
            print(f'  @{t:>4}km  {s["acc"]:.2f} vs bare {s["bare_acc"]:.2f}  d={s["delta_pp"]:+.2f}pp  '
                  f'fix/break={s["fixes"]}/{s["breaks"]}  p={s["mcnemar_p"]:.1e}')


if __name__ == '__main__':
    main()
