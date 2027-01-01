from neighborhood import *
from value22 import table21
def profile(ds):
    b,s,k=input21(ds)
    i,D,a=s.i,s.D,s.a
    x=lookup15(ds,b);h=scoring(ds).hit
    old=h[i,refine(b,s,k,x)]
    ok=layers(s)[4]
    names=np.where(s.ok,geoinfo(ds).named,'')
    val,f=np.unique(names[:,:7],return_counts=True)
    count=np.array([dict()]) if False else dict(zip(val,f))
    freq=np.array([[count.get(c,0) for c in r] for r in names])
    for src,eligible in [('greedy',i*0),('sampled',a),('G',i*0+6),('V',i*0+7),('unusual',np.where(ok&(names!=''),freq,1e9).argmin(1))]:
        j=eligible
        gap=D[i,k,j]
        gain=h[i,refine(b,s,j,x)]-old
        out=[]
        for flag in [(gap>25)&(gap<=200),(gap>200)&(gap<=750),(gap>750)&(gap<=2500),gap>2500]:
            chosen=ok[i,j]&flag
            out.append([int(chosen.sum()),*map(int,gain[chosen].sum(0))])
        print(ds,src,out)
if __name__=='__main__':
    for ds in DEV:profile(ds)
