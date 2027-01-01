"""Diagnostic counts only, never used to route or to select predictions."""
from locked37 import *
def audit(ds):
    b=scoring37(ds)
    with np.load(F37/ds/'arms.npz') as z:
        assert str(z['model'])==ver37()
        m=routes(b,z['q111'],z['n111'])
        mask=first_wave(b)
        t=z['t111']
        prev=routes(b,z['q110'],z['n110'])
        actual=t[m,b.i]
        full=b.hit[b.i,actual]
        print(ds,len(b.i),'planned flips',np.sum(prev!=m),'point changes',np.sum(t[prev,b.i]!=actual))
        for key in ['V','N']:
            for bought in [False,True]:
                use=((m>=2)==bought)&~mask if key=='V' else ((m%2==1)==bought)
                # Purchase audit uses actual terminal vs withholding one purchased reply.
                if not bought:continue
                alt=t[m-(2 if key=='V' else 1),b.i]
                diff=(full-b.hit[b.i,alt])[use]
                print(key,use.sum(),(actual[use]!=alt[use]).sum(),diff.sum(0),np.maximum(diff,0).sum(0),np.minimum(diff,0).sum(0))
if __name__=='__main__':
    for ds in ALL:audit(ds)
