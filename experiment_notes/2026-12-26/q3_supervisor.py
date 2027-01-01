"""Resume the eight Qwen3 experiments, with a restricted --bare-only recovery mode."""
import argparse
import csv
import fcntl
import json
import math
import os
import shutil
import signal
import socket
import subprocess as sp
import sys
import time
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import http_navig_runner as nav

ROOT = Path('/srv/geo')
MODEL = 'qwen3-vl-8b'
DATA = {'im2gps3k': ('im2gps3k_imgs', 2997), 'yfcc4k': ('yfcc4k_b', 4536)}
TASKS = {
    'navig': ('{ds}_navig_q3vl8b_t0.json', 1, 0.0),
    'geor_greedy': ('{ds}_georeasoner_greedy_raw.json', 1, 0.0),
    'navig_n5': ('{ds}_navig_q3vl8b_n5.json', 5, 1.0),
    'geor_n5': ('{ds}_georeasoner_sampleN5_raw.json', 5, 1.0),
}


def log(*msg):
    print(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), *msg, flush=True)


def inventory():
    sp.run(['sha256sum', '-c', 'runner_sha256.txt'], check=True)
    jobs = {}
    for ds, (images, count) in DATA.items():
        folder = ROOT / ds / images
        gps = ROOT / ds / (ds + '_gps.csv')
        with gps.open() as handle:
            rows = {r['photo_id'].strip(): (float(r['lat']), float(r['lon'])) for r in csv.DictReader(handle)}
        if len(rows) != count or len(nav.load_dataset(folder, gps)) != count:
            raise ValueError(f'GPS or image count mismatch for {ds}')
        for kind, (pattern, n, temp) in TASKS.items():
            jobs[kind + '_' + ds] = (kind, Path(pattern.format(ds=ds)), rows, folder, gps, n, temp)
    return jobs


def complete(job):
    kind, path, gt, _, _, n, temp = job
    if not path.exists():
        return False
    data = json.loads(path.read_text())
    records = data['records']
    if (data['total'] != len(gt) or data['temperature'] != temp or data.get('n', 1) != n
            or data.get('model', MODEL) != MODEL):
        raise ValueError(f'Incompatible checkpoint {path}')
    seen = set()
    ok = 0
    for r in records:
        i = str(r['photo_id'])
        if i not in gt or i in seen or not all(math.isclose(a, b, abs_tol=1e-6, rel_tol=0)
                for a, b in zip(gt[i], (r['gt_lat'], r['gt_lon']))):
            raise ValueError(f'Bad ID or ground truth {path} {i}')
        seen.add(i)
        if r['error'] is not None:
            continue
        if kind == 'navig':
            if not isinstance(r['raw_response'], str) or not r['raw_response'].strip():
                raise ValueError(f'No raw response {path} {i}')
            parsed = nav.parse_location(r['raw_response'])
            if (parsed['latitude'], parsed['longitude']) != (r['pred_lat'], r['pred_lon']):
                raise ValueError(f'Parsed coordinates differ {i}')
        elif len(r['samples']) != n or (kind == 'navig_n5' and len(r['candidates']) != n):
            raise ValueError(f'Incomplete samples {path} {i}')
        ok += 1
    return ok == len(gt)


def recover_t0(job, endpoint):
    _, path, _, folder, gps, _, _ = job
    dataset = nav.load_dataset(folder, gps)
    if len(dataset) != len(job[2]):
        raise RuntimeError('Image inventory changed')
    records = nav.load_existing(path)
    pending = iter(r for r in dataset if records.get(r['photo_id'], {}).get('error', True) is not None)
    count = errors = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        running = set()
        while True:
            while len(running) < 16 and errors < 12:
                row = next(pending, None)
                if row is None:
                    break
                running.add(pool.submit(nav.sample_one, row, endpoint, MODEL, 180, 2))
            if not running:
                break
            done, running = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                record = future.result()
                records[record['photo_id']] = record
                errors += int(record['error'] is not None)
                count += 1
                if count % 50 == 0:
                    nav.write_checkpoint(path, dataset, records)
                if count % 250 == 0:
                    log(path, 'present', len(records), 'new errors', errors)
    nav.write_checkpoint(path, dataset, records)


def free_cards():
    def query(mode, fields):
        return sp.check_output(['nvidia-smi', '--query-' + mode + '=' + fields,
                                '--format=csv,noheader,nounits'], text=True).splitlines()
    busy = set(query('compute-apps', 'gpu_uuid'))
    available = []
    for line in query('gpu', 'index,uuid,memory.free,utilization.gpu,compute_cap'):
        i, uuid, free, util, cap = map(str.strip, line.split(','))
        if uuid not in busy and float(cap) >= 8 and int(free) >= 36000 and int(util) <= 5:
            available.append(i)
    return available[:2]


def wait_cards():
    while True:
        free = free_cards()
        if free:
            time.sleep(20)
            still_free = free_cards()
            cards = [i for i in free if i in still_free]
            if cards:
                return cards
        log('WAIT_GPU', socket.gethostname(), 'next check in 120s')
        time.sleep(120)


def ready(url):
    try:
        with urllib.request.urlopen(url + '/models', timeout=5) as r:
            return MODEL in [x['id'] for x in json.load(r)['data']]
    except (OSError, ValueError, KeyError):
        return False


def serve(cards):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = str(sock.getsockname()[1])
    endpoint = 'http://127.0.0.1:' + port + '/v1'
    cmd = [sys.executable, '-m', 'vllm.entrypoints.openai.api_server',
           '--host', '127.0.0.1', '--port', port, '--model', 'Qwen/Qwen3-VL-8B-Instruct',
           '--served-model-name', MODEL, '--dtype', 'bfloat16', '--max-model-len', '8192',
           '--tensor-parallel-size', str(len(cards)), '--gpu-memory-utilization',
           '0.2' if len(cards) == 2 else '0.36', '--max-num-seqs', '8',
           '--limit-mm-per-prompt', '{"image":1}']
    log('START_VLLM', cards, port)
    with open('vllm_recovery.log', 'a') as out:
        proc = sp.Popen(cmd, start_new_session=True, stdout=out, stderr=sp.STDOUT,
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(cards)))
    return proc, endpoint


def stop(proc):
    # Only signal the process group created by this invocation.
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=45)
    except sp.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    except ProcessLookupError:
        pass


def run_job(name, job, endpoint):
    kind, path, _, folder, gps, n, temp = job
    log('RUN', name)
    if kind == 'navig':
        recover_t0(job, endpoint)
    else:
        script = 'navig_sample_n_runner.py' if kind == 'navig_n5' else 'sample_n_runner.py'
        with open(name + '.log', 'a') as out:
            sp.run([sys.executable, script, '--img_dir', folder, '--gps_csv', gps, '--out', path,
                    '--endpoint', endpoint, '--model', MODEL, '--workers', '8', '--n', str(n),
                    '--temperature', str(temp)], check=True, stdout=out, stderr=sp.STDOUT)
    if not complete(job):
        raise RuntimeError('Incomplete output ' + name)
    if kind == 'navig':
        data = json.loads(path.read_text())
        log('RESULT', name, data['parsed_coordinates'], data['summary_full_denominator'])
    Path('done_' + name).touch()
    log('VERIFIED', name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bare-only', action='store_true')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    lock = open('q3_chain.lock', 'a')
    if not args.check:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cache = ROOT / 'q3_runtime' / socket.gethostname()
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    if shutil.disk_usage(cache).free < 10 * 1024**3:
        raise RuntimeError('Insufficient cache space')
    for key in ['XDG_CACHE_HOME', 'VLLM_CACHE_ROOT', 'TORCHINDUCTOR_CACHE_DIR',
                'TRITON_CACHE_DIR', 'CUDA_CACHE_PATH', 'TMPDIR']:
        path = cache / key.lower()
        path.mkdir(mode=0o700, exist_ok=True)
        os.environ[key] = str(path)
    os.environ.update(HF_HOME=str(ROOT / 'hf_cache_qwen3vl8b'), HF_HUB_OFFLINE='1',
                      VLLM_USE_FLASHINFER_SAMPLER='0', PYTHONDONTWRITEBYTECODE='1')
    jobs = inventory()
    for name, job in jobs.items():
        ok = complete(job)
        log(name, 'verified' if ok else 'pending')
        if not ok and args.bare_only and job[0] != 'navig':
            raise RuntimeError('Unexpected incomplete existing job ' + name)
    if args.check:
        log('eligible cards now', free_cards())
        return
    for attempt in range(1, 6):
        if all(complete(j) for j in jobs.values()):
            break
        cards = wait_cards()
        proc, endpoint = serve(cards)
        try:
            for _ in range(180):
                if proc.poll() is not None:
                    raise RuntimeError(f'vLLM exited {proc.returncode}')
                if ready(endpoint):
                    break
                time.sleep(10)
            else:
                raise RuntimeError('vLLM readiness timeout')
            for name, job in jobs.items():
                if not complete(job):
                    if args.bare_only and job[0] != 'navig':
                        raise RuntimeError('Cannot rerun ' + name)
                    run_job(name, job, endpoint)
            break
        except (RuntimeError, sp.CalledProcessError) as exc:
            log('FAILED_ATTEMPT', attempt, exc)
            if attempt == 5:
                raise
        finally:
            stop(proc)
        time.sleep(60)
    if not all(complete(j) for j in jobs.values()):
        raise RuntimeError('Incomplete chain')
    for name in jobs:
        marker = Path('done_' + name)
        if not marker.exists():
            marker.touch()
    log('ALL_DONE_VERIFIED', len(jobs))


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()

