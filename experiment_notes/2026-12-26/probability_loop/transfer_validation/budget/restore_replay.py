"""Rebuild CPU tables from fresh archives. Keep the original manifests read-only."""
import prepare
import freeze
from evidence import Reader
from pathlib import Path
import json

def rebuild():
    doc=json.loads(freeze.manifest.read_text())
    assert freeze.sha(freeze.bundle)==doc['archive_sha256']
    assert freeze.asdict(freeze.REGIONAL)==doc['strategy']
    assert doc['budgets']=={k:list(v) for k,v in freeze.QUOTAS.items()}
    for key,h in doc['sources'].items():
        assert freeze.sha(freeze.ROOT/key)==h,key
    for name,h in doc['inputs'].items():
        if name!='extra_t0.gz':
            assert freeze.sha(freeze.TEMP/name)==h,name
    # T0 gzip headers include creation time. Reader checks the frozen FP16
    # source digests, row IDs and each pair of ground truth coordinates.
    reader=Reader()
    assert set(reader.extra)=={'im2gps3k','yfcc4k'}
    for ds in reader.extra:
        assert len(reader.extra[ds]['rows'])==len(reader.data[ds]['rows'])
    for ds,small in prepare.SPLITS:
        prepare.make(ds,small)

if __name__=='__main__':
    rebuild()
