from lock8 import *
from report_values import metric

def compare8(name):
    with np.load(NEW/name/'arms.npz') as z:
        assert str(z['model'])==version()
        print(name,'cal',np.round(z['metrics'].ravel(),4))
    with np.load(NEW/name/'boot.npz') as f:
        z=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    b=cohort7(name)
    n=len(b.i)
    def hits(d):
        return np.rint(d[0]*n/100).astype(int)
    for k in ['B11','C11','111','110','unc','react','no_geo']:
        a=z[k]
        d=a-np.maximum(0,z['five'])
        print(k,'joint',round((d[1:].min(1)>1.e-9).mean(),5),'vs B',hits(a-z['B11']),'vs8',hits(a))
        if k in ('C11','111'):
            print('vs5',hits(a-z['five']), 'acc',np.round(100*b.med.mean(0)+a[0],3),'vsB',metric(a-z['B11']))
    for k in ['110','react','unc','C11']:
        print('full vs',k,metric(z['111']-z[k]))
    for m in range(3):
        y=np.mean([z[k[:m]+'1'+k[m:]]-z[k[:m]+'0'+k[m:]] for k in ['00','01','10','11']],0)
        print('factor',m,metric(y))
if __name__=='__main__':
    for name in sys.argv[1:] or ALL:compare8(name)
