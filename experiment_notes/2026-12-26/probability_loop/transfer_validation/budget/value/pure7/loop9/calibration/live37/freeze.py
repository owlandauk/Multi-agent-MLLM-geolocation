"""Archive the exact V37 implementation and replay artifacts; emit only unlabeled historical priors for deployment."""
import sys,zipfile,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from locked37 import *
EXPECTED='ccc3822e91c6d8268bb7628864ae8492cfabcc4c8cda4043fc0b4dee333af8dd'
archive=HERE/'frozen_v37.zip'
def verify():
    with zipfile.ZipFile(archive) as z:
        for line in z.read('SHA256SUMS').decode().splitlines():
            sha,key=line.split('  ',1)
            assert sha==hashlib.sha256(z.read(key)).hexdigest(),key
        assert z.read('VERSION').decode()==EXPECTED
        print(len(z.namelist()),'files',archive.stat().st_size,hashlib.sha256(archive.read_bytes()).hexdigest())
def freeze():
    assert ver37()==EXPECTED
    project=HERE.parents[9]
    assert (project/'cvhci').is_dir(),project
    files={Path(x.__file__).resolve() for x in list(sys.modules.values()) if getattr(x,'__file__',None) and Path(x.__file__).resolve().is_relative_to(project)}
    files.add(HERE.parent/'check37.py')
    for name in ALL:
        with np.load(F37/name/'arms.npz') as z:assert str(z['model'])==EXPECTED
        files.update([F37/name/'arms.npz',F37/name/'boot.npz',DATA/(name+'_geo15.npz'),DATA/(name+'_gaz.npz')])
    files.update(LEX.glob('*.npz'))
    h,x,z,r,g=map(np.concatenate,zip(*(history7(ds) for ds in DEV[:2])))
    keep=~np.isin(g,np.load(ref.ROOT/'yfcc26k.npz')['group'])
    np.savez_compressed(HERE/'response_bank.npz',pre=h[keep],z=z[keep],utility=r[keep])
    files.add(HERE/'response_bank.npz')
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as out:
        checks=[]
        for path in sorted(files):
            assert path.is_file() and path.is_relative_to(project),path
            key=str(path.relative_to(project))
            body=path.read_bytes()
            out.writestr(key,body)
            checks.append(hashlib.sha256(body).hexdigest()+'  '+key)
        out.writestr('VERSION',EXPECTED)
        out.writestr('SHA256SUMS','\n'.join(checks)+'\n')
    archive.chmod(0o444)
if __name__=='__main__':
    if not archive.exists():freeze()
    verify()
