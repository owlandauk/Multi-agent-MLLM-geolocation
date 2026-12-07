"""Read-only audit of a frozen YFCC26k gate run before any number is reported.

Checks, in order (each emits PASS / FAIL / WARN; exit code 1 on any FAIL):
  A. every frozen hash in the manifest (snapshot, sources, prompt, evaluator, launcher)
  B. raw generations: fixed denominator, ID set, error == 0, n samples per record
  C. mapped generations: ID set == raw, error == 0, candidates per record, newer than raw
  D. final outputs exist and are newer than the raw generations they derive from
  E. independent re-implementation of descent gate + clustered medoid vs saved records
  F. independent recompute of every accuracy + fixes/breaks vs saved comparison report
  G. paired significance: exact McNemar p, Wald + multinomial-bootstrap 95% CI of delta-pp

Nothing in --work_dir is written; the report goes to --out (must be outside work_dir).

After the launcher finishes (on the server):
  python audit_frozen_gate_run.py --work_dir <experiment dir> --out /tmp/yfcc26k_audit.json
Dry-run against an archived result set:
  python audit_frozen_gate_run.py --work_dir <dir> --final_dir <dir>/archive_service_failure_20261207 \
      --n5_mapped <dir>/archive_service_failure_20261207/yfcc26k_georeasoner_sampleN5_mapped.json --out /tmp/a.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

THRESHOLDS = [1, 25, 200, 750, 2500]
TOL = 1e-9


class Audit:
    def __init__(self):
        self.items = []

    def check(self, section, name, ok, detail=None, warn=False):
        status = 'PASS' if ok else ('WARN' if warn else 'FAIL')
        self.items.append({'section': section, 'check': name, 'status': status, 'detail': detail})
        print(f'[{status}] {section} {name}' + (f' :: {detail}' if detail is not None else ''), flush=True)
        return ok

    @property
    def failed(self):
        return [i for i in self.items if i['status'] == 'FAIL']


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path):
    return json.loads(Path(path).read_text())


def records_of(payload):
    return payload['records'] if isinstance(payload, dict) else payload


def by_id(records):
    return {str(r['photo_id']): r for r in records}


def haversine(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def valid_point(rec, la='pred_lat', lo='pred_lon'):
    lat, lon = rec.get(la), rec.get(lo)
    if not isinstance(lat, (int, float)) or not isinstance(lon, (int, float)):
        return None
    if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    return lat, lon


def medoid(points):
    best, best_s = points[0], 1e18
    for la, lo in points:
        s = sum(haversine(la, lo, la2, lo2) for la2, lo2 in points)
        if s < best_s:
            best, best_s = (la, lo), s
    return best


# ---------------------------------------------------------------- A. hashes
def audit_hashes(a, work, manifest):
    sec = 'A.hash'
    bad = [f for f, h in manifest['snapshot_sha256'].items() if sha256(work / 'src' / f) != h]
    a.check(sec, 'snapshot_sha256 (%d files)' % len(manifest['snapshot_sha256']), not bad, bad or None)
    for key, h in manifest['source_sha256'].items():
        a.check(sec, 'source ' + key, sha256(Path(manifest[key])) == h, manifest[key])
    gen = manifest['generation']
    a.check(sec, 'prompt_sha256', sha256(work / gen['prompt_file']) == gen['prompt_sha256'])
    a.check(sec, 'evaluator_sha256', sha256(work / 'run_frozen_img3k_gates.py') == manifest['evaluator_sha256'])
    a.check(sec, 'launcher_sha256', sha256(work / 'yfcc26k_best_gate_full.sh') == manifest['launcher_sha256'])


# ---------------------------------------------------------------- B/C. generations
def audit_raw(a, path, n, temperature, ids_expected, denom):
    sec = 'B.raw:' + path.name
    if not a.check(sec, 'exists', path.exists()):
        return None
    raw = load_json(path)
    recs = raw['records']
    a.check(sec, 'n/temperature', raw.get('n') == n and raw.get('temperature') == temperature,
            {'n': raw.get('n'), 'temperature': raw.get('temperature')})
    a.check(sec, 'total == denominator', raw.get('total') == denom, raw.get('total'))
    ids = [str(r['photo_id']) for r in recs]
    a.check(sec, 'no duplicate IDs', len(ids) == len(set(ids)), len(ids) - len(set(ids)))
    a.check(sec, 'ID set == available_ids', set(ids) == ids_expected,
            {'missing': len(ids_expected - set(ids)), 'extra': len(set(ids) - ids_expected)})
    errors = [r for r in recs if r.get('error') is not None]
    kinds = {}
    for r in errors:
        k = str(r['error']).split(':')[0]
        kinds[k] = kinds.get(k, 0) + 1
    a.check(sec, 'request errors == 0', not errors,
            {'errors': len(errors), 'success': len(recs) - len(errors), 'kinds': kinds})
    wrong_n = sum(1 for r in recs if r.get('error') is None and len(r.get('samples', [])) != n)
    a.check(sec, f'every success has {n} samples', wrong_n == 0, wrong_n)
    empty = sum(1 for r in recs for s in r.get('samples', []) if not str(s.get('raw_response') or '').strip())
    a.check(sec, 'empty raw_response', empty == 0, empty, warn=True)
    raw['_path'] = path
    return raw


def audit_mapped(a, path, raw, n):
    sec = 'C.mapped:' + path.name
    if not a.check(sec, 'exists', path.exists()) or raw is None:
        return None
    recs = records_of(load_json(path))
    raw_ids = {str(r['photo_id']) for r in raw['records']}
    ids = [str(r['photo_id']) for r in recs]
    a.check(sec, 'ID set == raw', set(ids) == raw_ids and len(ids) == len(set(ids)),
            {'missing': len(raw_ids - set(ids)), 'extra': len(set(ids) - raw_ids), 'dupes': len(ids) - len(set(ids))})
    err = sum(1 for r in recs if r.get('error') is not None)
    a.check(sec, 'mapped errors == 0 (no stale placeholders)', err == 0, err)
    wrong = sum(1 for r in recs if r.get('error') is None and len(r.get('candidates', [])) != n)
    a.check(sec, f'{n} candidates per record', wrong == 0, wrong)
    invalid = sum(1 for r in recs if valid_point(r) is None)
    a.check(sec, 'invalid first coordinate (info; stays in denominator)', True, invalid)
    # Advisory only: a resumed runner rewrites the raw file (bumping mtime) even when no
    # record changes. Staleness is caught above by ID-set == raw and errors == 0.
    newer = path.stat().st_mtime >= raw['_path'].stat().st_mtime
    a.check(sec, 'mapped newer than raw (advisory)', newer,
            None if newer else 'raw rewritten after mapping', warn=True)
    return recs


# ---------------------------------------------------------------- E. gate recompute
def recompute_gate(pipeline, greedy, samples, gate):
    """Re-derive both gate stages without importing the frozen code. Returns
    (guarded_records, final_records, stats) as fresh dicts with pred_lat/pred_lon."""
    tau, gap_tau = gate['descent_tau_km'], gate['greedy_medoid_gap_km']
    radius, minimum = gate['cluster_radius_km'], gate['minimum_support_out_of_5']
    g_by, s_by = by_id(greedy), by_id(samples)
    guarded, final = [], []
    n_gated = n_null = overrides = 0
    for pr in pipeline:
        pid = str(pr['photo_id'])
        br = g_by[pid]
        lat, lon, fallback = pr.get('pred_lat'), pr.get('pred_lon'), False
        if None in (lat, lon, br.get('pred_lat'), br.get('pred_lon')):
            n_null += 1
        elif haversine(lat, lon, br['pred_lat'], br['pred_lon']) > tau:
            lat, lon, fallback = br['pred_lat'], br['pred_lon'], True
            n_gated += 1
        base = {'photo_id': pid, 'gt_lat': pr['gt_lat'], 'gt_lon': pr['gt_lon']}
        guarded.append({**base, 'pred_lat': lat, 'pred_lon': lon, 'fallback': fallback})
        override = False
        gp = valid_point(br)
        pts = [(c['lat'], c['lon']) for c in s_by[pid].get('candidates', []) if valid_point(c, 'lat', 'lon')]
        if gp is not None and pts:
            m = medoid(pts)
            if haversine(*gp, *m) > gap_tau and sum(haversine(*p, *m) <= radius for p in pts) >= minimum:
                lat, lon, override = m[0], m[1], True
                overrides += 1
        final.append({**base, 'pred_lat': lat, 'pred_lon': lon, 'fallback': fallback, 'override': override})
    return guarded, final, {'n_gated': n_gated, 'n_null_coords': n_null, 'cluster_overrides': overrides}


def same(x, y):
    if x is None or y is None:
        return x is None and y is None
    return abs(x - y) <= 1e-9


def audit_gate(a, final, stats, full):
    sec = 'E.gate'
    saved = by_id(full['records'])
    mine = by_id(final)
    a.check(sec, 'ID set', set(saved) == set(mine))
    mism = [pid for pid, r in mine.items() if pid in saved and not (
        same(r['pred_lat'], saved[pid].get('pred_lat')) and same(r['pred_lon'], saved[pid].get('pred_lon'))
        and r['fallback'] == bool(saved[pid].get('descent_gate_fallback'))
        and r['override'] == bool(saved[pid].get('clustered_medoid_override')))]
    a.check(sec, 'per-record decision + coordinate identical', not mism,
            {'mismatches': len(mism), 'examples': mism[:5]})
    gs = full.get('gate_stats', {})
    d = gs.get('descent', {})
    a.check(sec, 'gate_stats identical',
            d.get('n_gated') == stats['n_gated'] and d.get('n_null_coords') == stats['n_null_coords']
            and gs.get('cluster_overrides') == stats['cluster_overrides'],
            {'recomputed': stats, 'saved': gs})
    bad_gt = sum(1 for pid, r in mine.items() if pid in saved
                 and (saved[pid]['gt_lat'], saved[pid]['gt_lon']) != (r['gt_lat'], r['gt_lon']))
    a.check(sec, 'GT coordinates untouched', bad_gt == 0, bad_gt)


# ---------------------------------------------------------------- F/G. metrics + significance
def hit_vectors(records, order):
    idx = by_id(records)
    dist = []
    for pid in order:
        r = idx[pid]
        p = valid_point(r)
        dist.append(haversine(r['gt_lat'], r['gt_lon'], *p) if p else math.inf)
    return {t: [d <= t for d in dist] for t in THRESHOLDS}


def mcnemar_exact(f, b):
    n = f + b
    if n == 0:
        return 1.0
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2)
            for i in range(min(f, b) + 1)]
    mx = max(logs)
    return min(1.0, 2 * math.exp(mx) * sum(math.exp(x - mx) for x in logs))


def paired_stats(h_m, h_b, n, boot, seed):
    f = sum(1 for x, y in zip(h_m, h_b) if x and not y)
    b = sum(1 for x, y in zip(h_m, h_b) if y and not x)
    pf, pb = f / n, b / n
    delta = pf - pb
    se = math.sqrt(max(pf + pb - delta ** 2, 0.0) / n)
    res = {'fixes': f, 'breaks': b, 'delta_pp': delta * 100, 'mcnemar_exact_p': mcnemar_exact(f, b),
           'wald95_pp': [(delta - 1.96 * se) * 100, (delta + 1.96 * se) * 100], 'bootstrap95_pp': None}
    if boot:
        try:
            import numpy as np
        except ImportError:
            return res
        # Image-level paired bootstrap: each image is fix / break / tie, so resampling
        # images with replacement is exactly a multinomial over those three counts.
        draws = np.random.default_rng(seed).multinomial(n, [pf, pb, max(0.0, 1 - pf - pb)], size=boot)
        d = (draws[:, 0] - draws[:, 1]) / n * 100
        res['bootstrap95_pp'] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
        res['bootstrap_draws'] = boot
    return res


def audit_metrics_and_stats(a, methods, comparison, denom, boot, seed):
    order = sorted(by_id(methods['bare_navig7b']))
    hits = {name: hit_vectors(recs, order) for name, recs in methods.items()}
    acc = {name: {str(t): sum(h[t]) / denom * 100 for t in THRESHOLDS} for name, h in hits.items()}
    saved = comparison.get('metrics', {})
    for name in acc:
        if name not in saved:
            a.check('F.metrics', name, False, 'missing from saved comparison')
            continue
        ok = all(abs(acc[name][t] - saved[name]['accuracy_percent'][t]) < TOL for t in acc[name])
        a.check('F.metrics', name + ' accuracy identical', ok, {t: round(v, 3) for t, v in acc[name].items()})
    pairs = [(m, b) for m in ['clustered_medoid_best', 'guarded_descent']
             for b in ['georeasoner_greedy7b', 'bare_navig7b', 'bare_navig32b_bf16', 'raw_hierarchy']]
    pairs.append(('clustered_medoid_best', 'guarded_descent'))
    sig = {}
    for i, (m, b) in enumerate(pairs):
        key = f'{m}_vs_{b}'
        sig[key] = {str(t): paired_stats(hits[m][t], hits[b][t], denom, boot, seed + 100 * i + j)
                    for j, t in enumerate(THRESHOLDS)}
        sp = comparison.get('paired_comparisons', {}).get(key)
        if sp:
            ok = all(sp[str(t)]['fixes'] == sig[key][str(t)]['fixes']
                     and sp[str(t)]['breaks'] == sig[key][str(t)]['breaks'] for t in THRESHOLDS)
            a.check('F.paired', key + ' fixes/breaks identical', ok)
    print('\n== G. paired significance (delta-pp, exact McNemar p, 95% CI; bootstrap if numpy else Wald) ==')
    for key, per_t in sig.items():
        print(key)
        for t, s in per_t.items():
            ci = s['bootstrap95_pp'] or s['wald95_pp']
            print(f'  @{t:>4}km  d={s["delta_pp"]:+.2f}pp  fix/break={s["fixes"]}/{s["breaks"]}'
                  f'  p={s["mcnemar_exact_p"]:.1e}  CI=[{ci[0]:+.2f},{ci[1]:+.2f}]')
    return acc, sig


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--work_dir', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--final_dir', type=Path, help='dir holding final outputs (default: work_dir)')
    ap.add_argument('--n5_mapped', type=Path, help='override N=5 mapped file (dry-run on an archive)')
    ap.add_argument('--bootstrap', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    work = args.work_dir.resolve()
    final_dir = (args.final_dir or work).resolve()
    if args.out.resolve().is_relative_to(work):
        sys.exit('--out must be outside --work_dir (the audit is read-only)')

    a = Audit()
    manifest = load_json(work / 'frozen_manifest.json')
    denom = manifest['denominator']
    ids_expected = {str(x) for x in records_of(load_json(work / 'available_ids.json'))}
    a.check('A.denominator', 'available_ids == manifest denominator', len(ids_expected) == denom, len(ids_expected))
    audit_hashes(a, work, manifest)

    gen = manifest['generation']
    raws, mapped = {}, {}
    for stem, n, t in [('greedy', 1, gen['greedy_temperature']),
                       ('sampleN5', gen['sample_n'], gen['sample_temperature'])]:
        raws[stem] = audit_raw(a, work / f'yfcc26k_georeasoner_{stem}_raw.json', n, t, ids_expected, denom)
        mp = args.n5_mapped if (stem == 'sampleN5' and args.n5_mapped) else work / f'yfcc26k_georeasoner_{stem}_mapped.json'
        mapped[stem] = audit_mapped(a, mp, raws[stem], n)

    names = ['yfcc26k_best_gate_full.json', 'yfcc26k_best_gate_comparison.json', 'yfcc26k_best_gate_metrics.csv']
    finals = {nm: final_dir / nm for nm in names}
    present = {nm: p.exists() for nm, p in finals.items()}
    a.check('D.final', 'final outputs exist', all(present.values()), present)
    if all(present.values()) and args.final_dir is None:
        newest = max(r['_path'].stat().st_mtime for r in raws.values() if r)
        stale = [nm for nm, p in finals.items() if p.stat().st_mtime < newest]
        a.check('D.final', 'finals newer than raw generations', not stale, stale or None)
    if (work / 'run_status.json').exists():
        st = load_json(work / 'run_status.json')
        a.check('D.final', 'run_status complete / exit 0 (NFS, advisory)',
                st.get('state') == 'complete' and st.get('exit_code') == 0, st, warn=True)

    report = {'work_dir': str(work), 'final_dir': str(final_dir), 'denominator': denom}
    if all(present.values()) and mapped['greedy'] is not None and mapped['sampleN5'] is not None:
        pipeline = records_of(load_json(Path(manifest['pipeline_source'])))
        guarded, final, stats = recompute_gate(pipeline, mapped['greedy'], mapped['sampleN5'], manifest['gate'])
        full = load_json(finals['yfcc26k_best_gate_full.json'])
        audit_gate(a, final, stats, full)
        methods = {
            'raw_hierarchy': pipeline,
            'georeasoner_greedy7b': mapped['greedy'],
            'bare_navig7b': records_of(load_json(Path(manifest['bare7b_source']))),
            'bare_navig32b_bf16': records_of(load_json(Path(manifest['bare32b_source']))),
            'guarded_descent': guarded,
            'clustered_medoid_best': final,
        }
        comparison = load_json(finals['yfcc26k_best_gate_comparison.json'])
        acc, sig = audit_metrics_and_stats(a, methods, comparison, denom, args.bootstrap, args.seed)
        report.update({'gate_stats_recomputed': stats, 'accuracy_percent': acc, 'significance': sig})
    else:
        print('\n(skipping E/F/G: final outputs or mapped generations not available yet)')

    report['checks'] = a.items
    report['verdict'] = 'PASS' if not a.failed else 'FAIL'
    args.out.write_text(json.dumps(report, indent=2, default=str))
    print(f'\nVERDICT: {report["verdict"]}  ({len(a.failed)} FAIL, '
          f'{sum(i["status"] == "WARN" for i in a.items)} WARN)  -> {args.out}')
    sys.exit(0 if not a.failed else 1)


if __name__ == '__main__':
    main()
