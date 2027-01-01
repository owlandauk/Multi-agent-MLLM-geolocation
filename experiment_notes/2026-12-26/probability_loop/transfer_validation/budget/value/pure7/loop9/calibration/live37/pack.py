from pathlib import Path
import zipfile,hashlib
HERE=Path(__file__).resolve().parent
frozen=HERE/'frozen_v37.zip'
assert hashlib.sha256(frozen.read_bytes()).hexdigest()=='5b8b61b2420ebba9be557af8036e0849dda5debf0e03ca9a275e1e89e1b0019c'
with zipfile.ZipFile(frozen) as orig,zipfile.ZipFile(HERE/'deployment.zip','w',zipfile.ZIP_DEFLATED) as out:
    for key in orig.namelist():
        if key.endswith('.py') or key.endswith('response_bank.npz') or key=='VERSION':
            out.writestr(key,orig.read(key))
    for f in ['online37.py','control.py','score37.py']:
        if (HERE/f).exists():out.write(HERE/f,f)
