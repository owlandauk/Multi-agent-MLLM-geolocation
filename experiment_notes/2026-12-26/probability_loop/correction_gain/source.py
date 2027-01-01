from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'observation_control'))
from validate import *
from model import channels
from factorial import contrasts,product
from dispatch import country

HERE=Path(__file__).resolve().parent
