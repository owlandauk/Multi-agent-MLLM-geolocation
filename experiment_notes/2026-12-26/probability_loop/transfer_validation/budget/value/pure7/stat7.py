from bootstrap7 import *
def results(name):
    with np.load(DEST/name/'boot.npz') as z:
        assert str(z['digest'])==digest()
        return dict(zip(z['keys'],z['d'].transpose(1,0,2)))

def metric(x):
    return [x[0].mean(),*np.percentile(x[1:].mean(1),[2.5,97.5])]
def show(name):
    b=load7(name)
    z=results(name)
    a=z['A11']
    print(name,len(b.i),b.vlim,b.nlim)
    print('acc',np.round(b.med.mean(0)*100+a[0],3),'old',np.round(a[0]-z['old'][0],3))
    for k in ['7','8','old']:
        d=a-z[k]
        print('vs',k,np.rint(d[0]*len(b.i)/100).astype(int),np.round((d[1:]>1.e-9).mean(0),3),round((d[1:].min(1)>1.e-9).mean(),4),np.round(metric(d),3))
    for k in ['A11','old','region','geo','regional111','regional110','signed111','move111','far111','react','distance','finite']:
        d=z[k]-np.maximum(0,z['7'])
        print(k,round(z[k][0].mean(),3), 'joint',round((d[1:].min(1)>1e-9).mean(),4),'worst',round(d[0].min(),3))
    pairs={'slA':('A11','A01'),'dstA':('A11','A10'),'slterm':('only11','only01'),'dstterm':('only11','only10'),
           'vsgeom':('A11','geo'),'sl':('regional111','regional011'),'dst':('regional111','regional101'),
           'p':('regional111','regional110'),'PvsA':('regional111','A11'),'pSigned':('signed111','signed110'),
           'pPure':('finite','finite_now')}
    for k,(a,c) in pairs.items():
        print(k,np.round(metric(z[a]-z[c]),4))
    for m in range(3):
        y=np.mean([z['regional'+k[:m]+'1'+k[m:]]-z['regional'+k[:m]+'0'+k[m:]] for k in ['00','01','10','11']],0)
        print('factor',m,np.round(metric(y),4))
if __name__=='__main__':
    for name in sys.argv[1:] or ALL:show(name)
