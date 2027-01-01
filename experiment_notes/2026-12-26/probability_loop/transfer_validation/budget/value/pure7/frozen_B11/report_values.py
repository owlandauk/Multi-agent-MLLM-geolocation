"""Print numeric checks only."""
from confirm7 import *
def results(name):
    with np.load(FOLDER/name/'boot.npz') as z:
        assert str(z['digest'])==digest()
        return dict(zip(z['keys'],z['d'].transpose(1,0,2)))
def metric(v):
    return np.round(np.r_[v[0].mean(),np.percentile(v[1:].mean(1),[2.5,97.5])],4)
def show(name):
    z=results(name)
    a=z['B11']
    b=load7(name)
    print(name,len(b.i),b.vlim,b.nlim)
    print('acc',np.round(100*b.med.mean(0)+a[0],4),'old gain',np.round(a[0]-z['old'][0],4))
    for k in ['7','8','old']:
        d=a-z[k]
        print('vs',k,np.rint(d[0]*len(b.i)/100).astype(int),np.round((d[1:]>1.e-9).mean(0),3),round((d[1:].min(1)>1.e-9).mean(),5),metric(d))
    for k in ['B11','A11','old','111','110','pure','react']:
        d=z[k]-np.maximum(0,z['7'])
        print(k,round(z[k][0].mean(),3), 'joint',round((d[1:].min(1)>1e-9).mean(),5),'worst',round(d[0].min(),3))
    pairs={'sl':('B11','B01'),'dst':('B11','B10'),'slterm':('B11','only01'),'dstterm':('B11','only10'),
           'full':('111','B11'),'plan':('111','110'),'pure':('pure','pure_now')}
    for k in ['opinion','prior','repeat','coarse','guard','A11']:pairs[k]=('B11',k)
    for k,(a,c) in pairs.items():
        print(k,metric(z[a]-z[c]))
    for m in range(3):
        y=np.mean([z[k[:m]+'1'+k[m:]]-z[k[:m]+'0'+k[m:]] for k in ['00','01','10','11']],0)
        print('factor',m,metric(y))
if __name__=='__main__':
    for name in sys.argv[1:] or ALL:show(name)
