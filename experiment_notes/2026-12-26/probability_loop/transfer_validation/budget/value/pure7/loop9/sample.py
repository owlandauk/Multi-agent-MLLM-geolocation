import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lock8 import *
from dataclasses import dataclass
from scipy.special import softmax
DATA=ROOT/'loop9'
DATA.mkdir(exist_ok=True)
def score(b,k,base):
    return (b.hit[b.i,k]-b.hit[b.i,base]).sum(0)
def stats9(ds):
    b=cohort7(ds);i=b.i;s=visible(b);D=s.D
    k=decide(s)
    hyp=b.hit[i,k]
    j=2
    print(ds,'gap vs8', (hyp-b.med).sum(0),'recoverable to8', ((1-hyp)*b.med*(b.hit*s.ok[:,:,None]).max(1)).sum(0),'not',((1-hyp)*b.med*(1-(b.hit*s.ok[:,:,None]).max(1))).sum(0))
    pop=popularity(s.cc)
    for label,m in [('us',pop[i,k]>.15),('us0',pop[i,b.a]>.15),('agree',(D[i,b.a,6]<200)),('na',b.paid),('v',~s.v),('coarse',s.v&~s.spec[:,7]),('uncertain',s.text[:,:6].sum(1)<=3),('urban',s.spec[i,k]),('dense',(D[i,k,:6]<=750).sum(1)>=4),('nonconf',s.conf[:,0]<.7)]:
        print(label,m.sum(),(hyp-b.med)[m].sum(0))
if __name__=='__main__':
    for name in ['disjoint','original','yfcc4k']:stats9(name)
