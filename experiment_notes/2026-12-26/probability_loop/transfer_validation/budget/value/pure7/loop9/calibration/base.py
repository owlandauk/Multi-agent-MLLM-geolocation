from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from locked19 import *
from jackknife20 import input19
from duplicate17 import quality
from functools import lru_cache

def assay(fn,verbose=False):
    data=[]
    for name in DEV:
        b,s,k=input19(name)
        data.append(quality(name,fn(b,s,k),b,s,k))
    y={key:np.concatenate([r[key] for r in data]) for key in data[0]}
    def info(v):
        main=np.stack([v[0],v[1],v[2:].sum(0)])
        total=main.sum(1)
        return (int((v[2:].sum(1)>0).sum()),int(total.min()),int(total.sum()),int(main[:,4].min()))
    ranked=sorted(y.items(),key=lambda item:(info(item[1])[1]>=0,info(item[1])[3]>=-1,info(item[1])[0],info(item[1])[2]),reverse=True)
    for key,v in ranked[:8]:
        print(key,info(v),v[:2].sum(1),v[2:].sum(0))
    return y
