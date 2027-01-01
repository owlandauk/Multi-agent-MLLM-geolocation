"""One completion check and verified cache download. Does not query GPU state."""
import sys,subprocess,hashlib,tarfile,os,tempfile
from pathlib import Path
from inventory import sha
HERE=Path(__file__).resolve().parent
SERVER='/srv/geo/experiments/zoom43_923528b0'
def collect(host):
    if host not in ('44','48'):raise ValueError(host)
    cmd=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','-S',str(Path.home()/'.ssh'/('geo_zoom_'+host)),'geo-gpu'+host]
    def fetch(what):return subprocess.check_output(cmd+['cd '+SERVER+' && '+what])
    info=fetch('if test -s output.tar.gz && test "$(cat analysis.exit)" = 0; then sha256sum output.tar.gz; elif test -f analysis.exit; then tail -20 analysis.log >&2; tail -10 worker.log >&2; exit 1; else echo pending; fi').decode().strip()
    if info=='pending':
        print('No completed archive yet.');return
    blob=fetch('cat output.tar.gz')
    if sha(blob)!=info.split()[0]:raise ValueError('Transfer checksum')
    target=HERE/'cache'
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        tmp=Path(tmp)
        f=tmp/'result.tar.gz'
        f.write_bytes(blob)
        (tmp/'cache').mkdir()
        with tarfile.open(f) as tar:
            for t in tar:
                if not t.isfile():continue
                key=Path(t.name)
                if key.parent==Path('cache') and key.suffix=='.json':
                    (tmp/key).write_bytes(tar.extractfile(t).read())
                elif t.name=='analysis.json':
                    (tmp/'server_analysis.json').write_bytes(tar.extractfile(t).read())
        from cache43 import read
        read(tmp/'cache')
        if not target.exists():(tmp/'cache').rename(target)
        else:
            assert sha((target/'done.json').read_bytes())==sha((tmp/'cache/done.json').read_bytes())
        (tmp/'server_analysis.json').replace(HERE/'server_analysis.json')
    subprocess.run([sys.executable,'-B',str(HERE/'analyze43.py')],check=True)
    import json
    local=json.loads((HERE/'analysis.json').read_bytes())
    remote=json.loads((HERE/'server_analysis.json').read_bytes())
    assert local['metrics']==remote['metrics']
    print('Matched server metrics',info)
if __name__=='__main__':collect(sys.argv[1] if len(sys.argv)>1 else '44')
