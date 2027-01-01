"""Recompute the ten matched comparisons from archived outputs on CPU."""
import obs_hybrid, cross_cache, sys, json, hashlib
from cross_base import DIR, COMB, Path
from evidence import Reader

def build(ds,reader,choices=COMB,folder=DIR):
    obs_hybrid.DIR=cross_cache.DIR=folder
    lock=json.loads(Path(__file__).with_name('pivot_v1.lock.json').read_text())['settings']['inputs']
    if '345' in choices and not (folder/(ds+'_restricted.npz')).exists():
        obs_hybrid.make(ds,reader,True)
    for c in choices:
        f=folder/(ds+'_cross'+c+'.npz')
        if not f.exists():cross_cache.make(ds,reader,c)
        if folder==DIR:
            assert hashlib.sha256(f.read_bytes()).hexdigest()==lock[f.name],f.name

if __name__=='__main__':
    build(sys.argv[1],Reader(),sys.argv[2:] or COMB)
