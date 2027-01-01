"""Run a development screen by filename, for example python run.py dep_modes.py."""
import runpy
import sys
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
script=here/Path(sys.argv.pop(1)).name
if not script.name.startswith('dep_') or script.suffix!='.py':
    raise ValueError('Specify a development screen')
runpy.run_path(str(script),run_name='__main__')
