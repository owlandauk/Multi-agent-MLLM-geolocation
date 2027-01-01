"""Align selected images to frozen V43 and materialize paid-branch terminals."""
import json,io,zipfile,hashlib,gzip
from pathlib import Path
from freeze43 import ARCHIVE,LAB,BASE,sha
from final43 import np,source,coordinates,sets,load,geo,RADII
LOCK='923528b040f758a1534cd3dff72bf0d45be6429da35baa6e96182402f925cdf7'
SAMPLE='51fef38d6a3d4d7642a1e116972a5b814e8b7bfbb8d184ecdd62558630d3cbb2'
def materialize():
    assert sha(ARCHIVE.read_bytes())==LOCK
    assert sha((BASE/'manifest.json').read_bytes())==SAMPLE
    groups=json.loads((BASE/'manifest.json').read_bytes())
    with zipfile.ZipFile(ARCHIVE) as frozen:
        sums=json.loads(frozen.read('checksums.json'))
        for p,h in sums.items():
            if p.startswith('experiment_notes/'):
                assert sha((LAB.parents[1]/p).read_bytes())==h,p
        raw=json.loads(gzip.decompress(frozen.read(next(k for k in sums if k.endswith('/replay.json.gz')))))
        for ds,examples in groups.items():
            b,_=source(ds)
            rows=raw[ds]['rows']
            idx={r['id']:r['tie'] for r in rows}
            table={k:i for i,k in enumerate(b.tie)}
            ids=np.array([r['id'] for r in examples])
            ii=np.array([table[idx[k]] for k in ids])
            assert len(np.unique(ii))==2000
            assert min(max(r['wh']) for r in examples)>500
            origin=np.load(io.BytesIO(frozen.read('predictions/'+ds+'.npz')))
            assert np.array_equal(origin['tie'],b.tie)
            old=origin['position'][ii]
            mask=origin['mask'][ii]
            # Precompute each conditional prediction on its own paid branch.
            branches=np.stack([coordinates(ds,np.full(len(b.i),j))[ii] for j in range(4)],1)
            np.testing.assert_allclose(branches[np.arange(len(ii)),mask],old,atol=1.e-8)
            truth=load(ds)[0].gt[ii]
            refs=load(ds)[3]
            np.savez_compressed(BASE/(ds+'.npz'),ids=ids,group=b.group[ii],initial=b.P[ii,:7],anchor=b.a[ii],
                mask=mask,first=origin["first"][ii],branches=branches,gt=truth,seven=refs['five'][ii],eight=refs['eight'][ii])
            print(ds,np.bincount(mask),origin['hit'][ii].sum(0),len(set(b.group[ii])),flush=True)
if __name__=='__main__':materialize()
