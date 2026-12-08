#!/usr/bin/env python3
"""N-sample NAVIG direct-coordinate runner (coordinate-space self-consistency input).

Uses the NAVIG prompt and parser *imported* from http_navig_runner.py (must sit in the
same directory) so the query is byte-identical to the greedy bare baseline. Only the
sampling parameters differ (n, temperature, top_p). No retrieval, geocoding or training.

Recovery semantics (lessons from the YFCC26k gate-run audit):
  * a record counts as done only when error is None; failed records are retried on resume
  * submission is bounded (workers * 4 in flight), never the whole queue at once
  * checkpoint writes are atomic (tmp + fsync + os.replace); a write failure stops the run
  * after `--max_consecutive_failures` failed records with an unhealthy endpoint the run
    stops instead of writing a long tail of error placeholders
  * exit code: 0 only if every record succeeded; 2 otherwise
Output records carry `candidates: [{lat, lon, country, city}]` (one per sample).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from http_navig_runner import NAVIG_BASE_QUERY, load_dataset, parse_location  # noqa: E402


def build_payload(image_path: Path, model: str, n: int, temperature: float, top_p: float, max_tokens: int) -> dict:
    encoded = base64.b64encode(image_path.read_bytes()).decode('ascii')
    return {
        'model': model, 'n': n, 'temperature': temperature, 'top_p': top_p, 'max_tokens': max_tokens,
        'messages': [{'role': 'user', 'content': [
            {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + encoded}},
            {'type': 'text', 'text': NAVIG_BASE_QUERY},
        ]}],
    }


def call(endpoint: str, payload: dict, timeout: float) -> list[str]:
    req = urllib.request.Request(endpoint.rstrip('/') + '/chat/completions', data=json.dumps(payload).encode(),
                                 headers={'Content-Type': 'application/json'}, method='POST')
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode())
    return [str(c['message']['content']) for c in body['choices']]


def healthy(endpoint: str) -> bool:
    try:
        with urllib.request.urlopen(endpoint.rstrip('/') + '/models', timeout=15) as resp:
            return resp.status == 200
    except Exception:
        return False


def run_one(row: dict, args) -> dict:
    base = {'photo_id': row['photo_id'], 'gt_lat': row['gt_lat'], 'gt_lon': row['gt_lon']}
    error = None
    for attempt in range(args.retries + 1):
        try:
            raws = call(args.endpoint, build_payload(Path(row['image_path']), args.model, args.n, args.temperature,
                                                     args.top_p, args.max_tokens), args.timeout)
            if len(raws) != args.n:
                raise ValueError(f'expected {args.n} choices, got {len(raws)}')
            samples, cands = [], []
            for raw in raws:
                p = parse_location(raw)
                samples.append({'raw_response': raw, **p})
                cands.append({'lat': p['latitude'], 'lon': p['longitude'], 'country': p['country'], 'city': p['city']})
            return {**base, 'samples': samples, 'candidates': cands, 'error': None}
        except Exception as exc:  # retried, then recorded
            error = f'{type(exc).__name__}: {exc}'
            if attempt < args.retries:
                time.sleep(min(2 ** attempt * 5, 60))
    return {**base, 'samples': [], 'candidates': [], 'error': error}


def write_checkpoint(path: Path, dataset: list[dict], records: dict, args, done: bool) -> None:
    ordered = [records[r['photo_id']] for r in dataset if r['photo_id'] in records]
    ok = sum(r['error'] is None for r in ordered)
    payload = {
        'protocol': 'NAVIG base_query verbatim (imported); direct coordinates; n-sample; no retrieval/geocoding',
        'n': args.n, 'temperature': args.temperature, 'top_p': args.top_p, 'max_tokens': args.max_tokens,
        'model': args.model, 'total': len(dataset), 'records_present': len(ordered),
        'success_count': ok, 'failure_count': len(ordered) - ok, 'pending_count': len(dataset) - ok,
        'finished': done and ok == len(dataset), 'records': ordered,
    }
    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'w') as fh:
        json.dump(payload, fh, ensure_ascii=False)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--img_dir', required=True)
    ap.add_argument('--gps_csv', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--endpoint', default='http://127.0.0.1:7822/v1')
    ap.add_argument('--model', default='qwen2.5-vl-7b')
    ap.add_argument('--n', type=int, default=5)
    ap.add_argument('--temperature', type=float, default=1.0)
    ap.add_argument('--top_p', type=float, default=0.95)
    ap.add_argument('--max_tokens', type=int, default=160)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--retries', type=int, default=3)
    ap.add_argument('--timeout', type=float, default=240.0)
    ap.add_argument('--checkpoint_every', type=int, default=25)
    ap.add_argument('--max_consecutive_failures', type=int, default=20)
    ap.add_argument('--limit', type=int, default=None, help='smoke tests only')
    args = ap.parse_args()

    out = Path(args.out)
    dataset = load_dataset(Path(args.img_dir), Path(args.gps_csv))
    if args.limit:
        dataset = dataset[:args.limit]
    records = {}
    if out.exists():
        prev = json.loads(out.read_text())
        for key in ('n', 'temperature', 'top_p', 'max_tokens', 'model'):
            if prev.get(key) != getattr(args, key):
                sys.exit(f'resume mismatch on {key}: file={prev.get(key)} args={getattr(args, key)}')
        records = {str(r['photo_id']): r for r in prev['records']}
    todo = [r for r in dataset if records.get(r['photo_id'], {}).get('error', 'missing') is not None]
    print(json.dumps({'total': len(dataset), 'already_ok': len(dataset) - len(todo), 'todo': len(todo)}), flush=True)

    since_ckpt, consecutive_fail, stop = 0, 0, False
    queue = iter(todo)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        inflight = set()

        def refill():
            while not stop and len(inflight) < args.workers * 4:
                row = next(queue, None)
                if row is None:
                    return
                inflight.add(pool.submit(run_one, row, args))

        refill()
        while inflight:
            finished, _ = wait(inflight, return_when=FIRST_COMPLETED)
            for fut in finished:
                inflight.discard(fut)
                rec = fut.result()
                records[rec['photo_id']] = rec
                since_ckpt += 1
                consecutive_fail = consecutive_fail + 1 if rec['error'] else 0
            if consecutive_fail >= args.max_consecutive_failures and not healthy(args.endpoint):
                print(json.dumps({'stop': 'endpoint unhealthy', 'consecutive_failures': consecutive_fail}), flush=True)
                stop = True
            if since_ckpt >= args.checkpoint_every:
                try:
                    write_checkpoint(out, dataset, records, args, done=False)
                except Exception as exc:
                    print(json.dumps({'stop': 'checkpoint write failed', 'error': repr(exc)}), flush=True)
                    stop = True
                    for f in inflight:
                        f.cancel()
                    raise
                since_ckpt = 0
                ok = sum(r['error'] is None for r in records.values())
                print(json.dumps({'success': ok, 'total': len(dataset)}), flush=True)
            refill()
    write_checkpoint(out, dataset, records, args, done=not stop)
    ok = sum(records.get(r['photo_id'], {}).get('error', 'missing') is None for r in dataset)
    print(json.dumps({'final_success': ok, 'total': len(dataset), 'stopped_early': stop}), flush=True)
    sys.exit(0 if ok == len(dataset) else 2)


if __name__ == '__main__':
    main()
